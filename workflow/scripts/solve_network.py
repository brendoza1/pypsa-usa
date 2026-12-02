"""
Solves optimal operation and capacity for a network with the option to
iteratively optimize while updating line reactances.

This script is used for optimizing the electrical network as well as the
sector coupled network.

Description
-----------

Total annual system costs are minimised with PyPSA. The full formulation of the
linear optimal power flow (plus investment planning
is provided in the
`documentation of PyPSA <https://pypsa.readthedocs.io/en/latest/optimal_power_flow.html#linear-optimal-power-flow>`_.

The optimization is based on the :func:`network.optimize` function.
Additionally, some extra constraints specified in :mod:`solve_network` are added.

.. note::

    The rules ``solve_elec_networks`` and ``solve_sector_networks`` run
    the workflow for all scenarios in the configuration file (``scenario:``)
    based on the rule :mod:`solve_network`.
"""

import logging
import os

import numpy as np
import pandas as pd
import pypsa
import yaml
from _helpers import (
    configure_logging,
    log_network_schema,
    update_config_from_wildcards,
)
from constants import HOURS_PER_YEAR
from opts.bidirectional_link import add_bidirectional_link_constraints
from opts.interchange import add_interchange_constraints
from opts.interfaces import add_interface_transmission_limits
from opts.land import add_land_use_constraints
from opts.policy import (
    add_regional_co2limit,
    add_RPS_constraints,
    add_RPS_constraints_sector,
    add_technology_capacity_target_constraints,
    apply_forced_retirements,
)
from opts.reserves import (
    add_ERM_constraints,
    store_ERM_duals,
)
from opts.sector import (
    add_cooling_heat_pump_constraints,
    add_demand_response_constraint,
    add_ev_generation_constraint,
    add_fossil_generation_constraint,
    add_gshp_capacity_constraint,
    add_ng_import_export_limits,
    add_sector_co2_constraints,
    add_sector_demand_response_constraints,
    add_water_heater_constraints,
)

logger_gurobi = logging.getLogger("gurobipy")
logger_gurobi.propagate = False

logger = logging.getLogger(__name__)
logging.getLogger("pypsa.network.power_flow").setLevel(logging.WARNING)


def prepare_network(n, solve_opts=None):
    if "clip_p_max_pu" in solve_opts:
        df = n.generators_t.p_max_pu
        n.generators_t.p_max_pu = df.where(df > solve_opts["clip_p_max_pu"], other=0.0)
        df = n.generators_t.p_min_pu
        n.generators_t.p_min_pu = df.where(df > solve_opts["clip_p_max_pu"], other=0.0)

        df = n.links_t.p_max_pu
        n.links_t.p_max_pu = df.where(df > solve_opts["clip_p_max_pu"], other=0.0)
        df = n.links_t.p_min_pu
        n.links_t.p_min_pu = df.where(df > solve_opts["clip_p_max_pu"], other=0.0)

        df = n.storage_units_t.inflow
        n.storage_units_t.inflow = df.where(df > solve_opts["clip_p_max_pu"], other=0.0)
    load_shedding = solve_opts.get("load_shedding")
    if load_shedding:
        # intersect between macroeconomic and surveybased willingness to pay
        # http://journal.frontiersin.org/article/10.3389/fenrg.2015.00055/full
        # TODO: retrieve color and nice name from config
        logger.warning("Adding load shedding generators.")
        n.add("Carrier", "load", color="#dd2e23", nice_name="Load shedding")
        buses_i = n.buses.query("carrier == 'AC'").index
        if not np.isscalar(load_shedding):
            # TODO: do not scale via sign attribute (use Eur/MWh instead of Eur/kWh)
            load_shedding = 1e2  # Eur/kWh

        n.add(
            "Generator",
            buses_i,
            " load",
            bus=buses_i,
            carrier="load",
            sign=1e-3,  # Adjust sign to measure p and p_nom in kW instead of MW
            marginal_cost=load_shedding,  # Eur/kWh
            p_nom=1e9,  # kW
        )

    if solve_opts.get("noisy_costs"):  ##random noise to costs of generators
        for t in n.components:
            if "marginal_cost" in t.static:
                t.static["marginal_cost"] += 1e-2 + 2e-3 * (np.random.random(len(t.static)) - 0.5)

        for t in (n.components[c] for c in ["Line", "Link"]):
            t.static["capital_cost"] += (1e-1 + 2e-2 * (np.random.random(len(t.static)) - 0.5)) * t.static["length"]

    if solve_opts.get("nhours"):
        nhours = solve_opts["nhours"]
        # Get first nhours for each level of the multi-index
        first_nhours = pd.MultiIndex.from_tuples(
            [
                snap
                for year in n.snapshots.get_level_values(0).unique()
                for snap in n.snapshots[n.snapshots.get_level_values(0) == year][:nhours]
            ],
            names=n.snapshots.names,
        )
        n.set_snapshots(first_nhours)
        n.snapshot_weightings[:] = HOURS_PER_YEAR / nhours

    return n


def extra_functionality(n, snapshots):
    """
    Collects supplementary constraints which will be passed to
    ``pypsa.optimization.optimize``.

    If you want to enforce additional custom constraints, this is a good
    location to add them. The arguments ``opts`` and
    ``snakemake.config`` are expected to be attached to the network.
    """
    opts = n.opts
    config = n.config
    sector_enabled = "sector" in opts

    # Make snakemake available in function scope if it exists in global scope
    global_snakemake = globals().get("snakemake")

    # Define constraint application functions in a registry
    # Each function should take network and necessary parameters
    constraint_registry = {
        "RPS": lambda: (
            add_RPS_constraints(n, config, global_snakemake) if n.generators.p_nom_extendable.any() else None
        ),
        "REM": lambda: add_regional_co2limit(n, config) if n.generators.p_nom_extendable.any() else None,
        "ERM": lambda: (
            add_ERM_constraints(n, snapshots, config, global_snakemake) if n.generators.p_nom_extendable.any() else None
        ),
        "TCT": lambda: (
            add_technology_capacity_target_constraints(n, config) if n.generators.p_nom_extendable.any() else None
        ),
    }

    # Some constraints have different logic for sector networks
    if sector_enabled:
        constraint_registry["RPS"] = lambda: (
            add_RPS_constraints_sector(n, config, global_snakemake) if n.generators.p_nom_extendable.any() else None
        )
        constraint_registry["REM"] = lambda: (
            add_sector_co2_constraints(n, config) if n.generators.p_nom_extendable.any() else None
        )

    # Apply constraints based on options
    for opt in opts:
        if opt in constraint_registry:
            constraint_registry[opt]()

    # Always apply land use constraints
    add_land_use_constraints(n)

    # Always apply bidirectional link constraints
    add_bidirectional_link_constraints(n)

    # Apply demand response if configured
    dr_config = config["electricity"].get("demand_response", {})
    if dr_config:
        add_demand_response_constraint(n, config, sector_enabled)

    # Apply interchange constraints if configured
    if config["electricity"].get("imports", {}).get("enable", False):
        if config["electricity"].get("imports", {}).get("volume_limit", False):
            add_interchange_constraints(n, config, "imports", sector_enabled)

    # Apply interchange constraints if configured
    if config["electricity"].get("exports", {}).get("enable", False):
        if config["electricity"].get("exports", {}).get("volume_limit", False):
            add_interchange_constraints(n, config, "exports", sector_enabled)

    # Apply aggregate interface transmission limits if configured
    if config["model_topology"].get("interface_transmission_limits", False):
        add_interface_transmission_limits(n, global_snakemake.input.interface_limits)

    # Apply sector-specific constraints if sector is enabled
    if sector_enabled:
        # Heat pump constraints
        add_cooling_heat_pump_constraints(n, config)

        # Apply GSHP capacity constraint if urban/rural not split
        if not config["sector"]["service_sector"].get("split_urban_rural", False):
            add_gshp_capacity_constraint(n, config, global_snakemake)

        # Natural gas import/export constraints
        if config["sector"]["natural_gas"].get("imports", False):
            add_ng_import_export_limits(n, config)

        # Water heater constraints
        water_config = config["sector"]["service_sector"].get("water_heating", {})
        if not water_config.get("simple_storage", True):
            add_water_heater_constraints(n, config)

        # EV generation constraints
        if config["sector"]["transport_sector"].get("ev_policy", {}):
            add_ev_generation_constraint(n, config, global_snakemake)

        # Sector demand response constraints
        add_sector_demand_response_constraints(n, config)

        # Fossil generation constraints
        add_fossil_generation_constraint(n, config)



NEAR_OPTIMAL_GAP_PCT = 1.0  # accept a stalled barrier solve within this primal-dual gap
CAREFUL_OPTIONS = {"NumericFocus": 3, "BarHomogeneous": 1, "ObjScale": -0.5, "crossover": 0}


def _barrier_quality(log_fn):
    """Primal-dual gap (%) and primal infeasibility of the last barrier iteration in a Gurobi log."""
    import re
    out = {"gap_pct": float("nan"), "primal_inf": float("nan")}
    if not log_fn:
        return out
    row = re.compile(r"^\s*\d+\*?\s+([-+.\deE]+)\s+([-+.\deE]+)\s+([-+.\deE]+)\s+([-+.\deE]+)\s+[-+.\deE]+\s+\d+s\s*$")
    last = None
    with open(log_fn) as f:
        for line in f:
            m = row.match(line)
            if m:
                last = m
    if last:
        p, d = float(last.group(1)), float(last.group(2))
        out = {"gap_pct": 100 * abs(p - d) / max(abs(p), 1e-9), "primal_inf": float(last.group(3))}
    return out


def run_optimize(n, rolling_horizon, skip_iterations, cf_solving, **kwargs):
    """Initiate the correct type of pypsa.optimize function."""
    if rolling_horizon:
        kwargs["horizon"] = cf_solving.get("horizon", 365)
        kwargs["overlap"] = cf_solving.get("overlap", 0)
        n.optimize.optimize_with_rolling_horizon(**kwargs)
        status, condition = "", ""
    elif skip_iterations:
        status, condition = n.optimize(**kwargs)
    else:
        kwargs["track_iterations"] = (cf_solving.get("track_iterations", False),)
        kwargs["min_iterations"] = (cf_solving.get("min_iterations", 4),)
        kwargs["max_iterations"] = (cf_solving.get("max_iterations", 6),)
        status, condition = n.optimize.optimize_transmission_expansion_iteratively(
            **kwargs,
        )

    if status != "ok" and not rolling_horizon:
        logger.warning(
            f"Solving status '{status}' with termination condition '{condition}'",
        )
    if "infeasible" in condition:
        n.model.print_infeasibilities()
        raise RuntimeError("Solving status 'infeasible'")


def _stash_original_nominal(n: pypsa.Network) -> None:
    """Snapshot the pre-solve p_nom / e_nom into `*_initial` once, on first call.

    PyPSA's statistics use `n.components[c].static[p_nom]` as the "installed" baseline. The
    myopic freeze loop overwrites p_nom with p_nom_opt between horizons, which
    erases the original baseline. Stashing it lets us restore it after the
    final horizon so downstream tools can recover (p_nom_opt - p_nom_initial)
    as "what was actually built across all horizons".
    """
    for c in (n.components[name] for name in ["Generator", "Link", "StorageUnit", "Store"]):
        attr = "e_nom" if c.name == "Store" else "p_nom"
        col = f"{attr}_initial"
        if col not in c.static.columns:
            c.static[col] = c.static[attr]


def _restore_original_nominal(n: pypsa.Network) -> None:
    """Restore stashed pre-solve p_nom / e_nom so statistics see original baseline."""
    for c in (n.components[name] for name in ["Generator", "Link", "StorageUnit", "Store"]):
        attr = "e_nom" if c.name == "Store" else "p_nom"
        col = f"{attr}_initial"
        if col in c.static.columns:
            c.static[attr] = c.static[col]


def set_cumulative_volume_limit(n: pypsa.Network, period: int, totals: dict) -> None:
    """Make the line-volume limit (lv<x>) cumulative over the myopic horizons.

    PyPSA's transmission_volume_expansion_limit only sums *extendable* lines/links. After a horizon is
    frozen, its links are no longer extendable, so the next horizon would get the full allowance again
    (v1.25 would allow +25% per horizon). Here the right-hand side becomes the total allowance minus the
    volume already fixed in service this period, so the whole pathway stays within <x> x today's volume.
    `totals` holds each limit's original constant (filled on the first call).
    """
    glcs = n.global_constraints[n.global_constraints.type == "transmission_volume_expansion_limit"]
    for name, glc in glcs.iterrows():
        totals.setdefault(name, float(glc.constant))
        car = [c.strip() for c in glc.carrier_attribute.split(",")]
        fixed = 0.0
        for c, attr in [("Line", "s_nom"), ("Link", "p_nom")]:
            df = n.components[c].static
            if df.empty:
                continue
            active = (df.build_year <= period) & (df.build_year + df.lifetime > period)
            sel = df[df.carrier.isin(car) & active & ~df[f"{attr}_extendable"]]
            fixed += float((sel[attr] * sel.length).sum())
        n.global_constraints.loc[name, "constant"] = totals[name] - fixed
        logger.info(f"{name} {period}: allowance {totals[name]:,.0f}, fixed in service {fixed:,.0f}, "
                    f"left {totals[name] - fixed:,.0f} MW-km")


def freeze_prior_periods(n: pypsa.Network, prior_period: int):
    renewable_carriers = set(n.config["electricity"].get("renewable_carriers", []))
    for c in (n.components[name] for name in ["Generator", "Link", "StorageUnit", "Store"]):
        # empty components carry an int64 index under pypsa v1, which breaks .str
        if c.static.empty:
            continue
        attr = "e_nom" if c.name == "Store" else "p_nom"

        prior = c.static.build_year <= prior_period
        # Only assets explicitly tagged "existing" in their name (split out by
        # attach_multihorizon_existing_generators in add_extra_components.py) AND
        # not on a renewable carrier are eligible for economic retirement. Renewables
        # attrite via lifetime, not economics, so they're excluded even if their name
        # happens to match.
        existing = c.static.index.str.contains("existing", case=False, na=False)
        not_renewable = ~c.static["carrier"].isin(renewable_carriers)
        retirable = prior & existing & not_renewable

        # lock in the optimized capacity from the prior period as the starting point
        # for the next period — without this, p_nom still holds the pre-solve value
        # (e.g. 0 for a new-build), so the next period's dispatch constraints would
        # see the wrong installed capacity
        c.static.loc[prior, attr] = c.static.loc[prior, attr + "_opt"]

        # freeze all prior-period assets by default; the optimizer cannot add more
        # capacity through assets that have already been built
        c.static.loc[prior, attr + "_extendable"] = False

        # "existing" vintage assets carry p_nom_min=0 already (set by the split in
        # add_extra_components.py), so flipping them back to extendable lets the
        # optimizer retire them by shrinking p_nom toward zero; p_nom_max is capped
        # at the locked-in capacity so no new capacity can be added through this asset
        c.static.loc[retirable, attr + "_extendable"] = True
        c.static.loc[retirable, attr + "_max"] = c.static.loc[retirable, attr]


def solve_network(n, config, solving, opts="", **kwargs):
    set_of_options = solving["solver"]["options"]
    cf_solving = solving["options"]

    foresight = snakemake.params.foresight
    kwargs["multi_investment_periods"] = True

    kwargs["solver_options"] = solving["solver_options"][set_of_options] if set_of_options else {}
    kwargs["solver_name"] = solving["solver"]["name"]
    kwargs["extra_functionality"] = extra_functionality
    kwargs["transmission_losses"] = cf_solving.get("transmission_losses", False)
    kwargs["linearized_unit_commitment"] = cf_solving.get(
        "linearized_unit_commitment",
        False,
    )
    kwargs["assign_all_duals"] = cf_solving.get("assign_all_duals", False)

    sns_portion = cf_solving.get("snapshot_portion", None)
    if sns_portion:
        logger.info(f"Optimizing over snapshots from {sns_portion['start']} to {sns_portion['end']}")
        sns_portion = pd.date_range(start=sns_portion["start"], end=sns_portion["end"], freq="h")
        sns = n.snapshots
        sns_portion = sns[sns.get_level_values(1).isin(sns_portion)]
        sns_portion.name = "snapshot"
        kwargs["snapshots"] = sns_portion

    rolling_horizon = cf_solving.pop("rolling_horizon", False)
    skip_iterations = cf_solving.pop("skip_iterations", False)
    if not n.lines.s_nom_extendable.any():
        skip_iterations = True
        logger.info("No expandable lines found. Skipping iterative solving.")

    # add to network for additional_constraints
    n.config = config
    n.opts = opts

    match foresight:
        case "perfect":
            run_optimize(n, rolling_horizon, skip_iterations, cf_solving, **kwargs)
        case "myopic":
            _stash_original_nominal(n)
            base_gc = n.global_constraints.index.copy()
            gc_by_period, status_by_period, quality_by_period = [], {}, {}
            lv_totals = {}
            for i, planning_horizon in enumerate(n.investment_periods):
                sns_horizon = n.snapshots[n.snapshots.get_level_values(0) == planning_horizon]
                kwargs["snapshots"] = sns_horizon
                set_cumulative_volume_limit(n, int(planning_horizon), lv_totals)

                if "TCT" in opts:
                    apply_forced_retirements(n, planning_horizon, config)

                careful = str(int(planning_horizon)) in os.environ.get("CAREFUL_YEARS", "").split(",")
                first = {**kwargs, "solver_options": {**kwargs["solver_options"], **CAREFUL_OPTIONS}} if careful else kwargs
                run_optimize(n, rolling_horizon, skip_iterations, cf_solving, **first)
                quality = {"gap_pct": 0.0, "primal_inf": 0.0, "retried": False}
                if str(getattr(n.model, "termination_condition", "")) == "suboptimal":
                    # Barrier stalled short of its tolerances (the 2045 California year). Crossover would
                    # take many hours single-threaded, so keep the barrier answer when its primal-dual gap
                    # is small; otherwise re-solve this horizon once with numerically careful settings.
                    quality = {**_barrier_quality(kwargs.get("log_fn")), "retried": False}
                    if not quality["gap_pct"] <= NEAR_OPTIMAL_GAP_PCT:
                        logger.warning(f"{planning_horizon}: suboptimal, gap {quality['gap_pct']:.2f}%; "
                                       "re-solving with NumericFocus")
                        stale = n.global_constraints.index.difference(base_gc)
                        if len(stale):
                            n.remove("GlobalConstraint", stale)  # written back by the first attempt
                        retry = {**kwargs, "solver_options": {**kwargs["solver_options"], **CAREFUL_OPTIONS}}
                        run_optimize(n, rolling_horizon, skip_iterations, cf_solving, **retry)
                        if str(getattr(n.model, "termination_condition", "")) == "suboptimal":
                            quality = {**_barrier_quality(kwargs.get("log_fn")), "retried": True}
                        else:
                            quality = {"gap_pct": 0.0, "primal_inf": 0.0, "retried": True}
                status = str(getattr(n.model, "status", ""))
                cond = str(getattr(n.model, "termination_condition", ""))
                if cond == "suboptimal" and quality["gap_pct"] <= NEAR_OPTIMAL_GAP_PCT:
                    cond = "near-optimal"
                status_by_period[int(planning_horizon)] = (status, cond)
                quality_by_period[int(planning_horizon)] = {**quality, "termination": cond}

                # Global constraints that the solve wrote back from the model (CO2 cap, ERM, custom targets)
                # have no bus, so the next horizon's consistency check rejects them. Keep their shadow
                # prices per horizon and drop them before solving the next one.
                added = n.global_constraints.index.difference(base_gc)
                if len(added):
                    gc_by_period.append(n.global_constraints.loc[added].assign(period=int(planning_horizon)))
                    n.remove("GlobalConstraint", added)

                logger.info(f"Preparing brownfield from {planning_horizon}")
                freeze_prior_periods(n, planning_horizon)
            # Restore the pre-solve p_nom/e_nom baseline so downstream statistics
            # and plots can compute (p_nom_opt - p_nom) = what was actually built
            # across the myopic horizons. Without this, the inter-period freeze
            # leaves p_nom == p_nom_opt and the "new capacity" signal is zero.
            _restore_original_nominal(n)
            for name, total in lv_totals.items():  # saved network keeps the pathway-wide allowance
                n.global_constraints.loc[name, "constant"] = total
            n.global_constraints_by_period = pd.concat(gc_by_period) if gc_by_period else pd.DataFrame()
            n.status_by_period = status_by_period
            n.quality_by_period = quality_by_period
        case _:
            raise ValueError(f"Invalid foresight option: '{foresight}'. Must be 'perfect' or 'myopic'.")

    return n


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "solve_network",
            interconnect="eastern",
            simpl="120",
            clusters="6m",
            ll="v1.0",
            opts="1h-TCT",
            sector="E-G",
            planning_horizons="2030",
        )
    configure_logging(snakemake)
    update_config_from_wildcards(snakemake.config, snakemake.wildcards)

    opts = snakemake.wildcards.opts
    opts = [o for o in opts.split("-") if o != ""]
    solve_opts = snakemake.params.solving["options"]

    # sector specific co2 options
    if snakemake.wildcards.sector != "E":
        opts.append("sector")

    np.random.seed(solve_opts.get("seed", 123))

    n = pypsa.Network(snakemake.input.network)
    schema_entry = log_network_schema(n, stage="entry")

    n = prepare_network(
        n,
        solve_opts,
    )

    n = solve_network(
        n,
        config=snakemake.config,
        solving=snakemake.params.solving,
        opts=opts,
        log_fn=snakemake.log.solver,
    )

    if "ERM" in opts:
        store_ERM_duals(n)

    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))
    log_network_schema(n, stage="exit", baseline=schema_entry)
    n.export_to_netcdf(snakemake.output[0])
    with open(snakemake.output.config, "w") as file:
        yaml.dump(
            n.meta,
            file,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
        )
