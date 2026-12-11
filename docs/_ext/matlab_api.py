"""Generate the MATLAB API page (api/matlab.md) from the help text of matlab/+ddma/*.m.

MATLAB help text is plain text (``help ddma.fit`` shows it as written), so it is reproduced
verbatim under each function's signature rather than parsed as reStructuredText. The page is
written before every build; the grouping below must list every function of the package
(the build fails otherwise, so a new function can't be left out of the reference).
"""

from __future__ import annotations

import re
from pathlib import Path

GROUPS = [
    (
        "Partitions",
        "Grids are cell arrays of edge vectors, one per coordinate. Cell subscripts are 0-based "
        "(as in Python); linear indices are 1-based, column-major.",
        "uniform_partition margin_partition data_partition grid_shape cell_bounds cells_inside "
        "cells_meeting locate searchsorted all_subs all_subs_of flat_index",
    ),
    (
        "Models of monotone systems",
        "",
        "transitions_to_data fit fit_update intersect compact bounds f_bounds contains widths "
        "bounded_fraction is_empty msm_bounds msm_f_bounds msm_estimate msm_is_consistent "
        "msm_box_bounds",
    ),
    (
        "Models of systems with bounded derivatives",
        "",
        "bd_fit bd_update bd_update_local growth_map estimate_derivative_bounds "
        "scenario_confidence max_min_affine",
    ),
    (
        "Abstraction",
        "A fitted map, or any model of the model contract (roadmap M1.2): a struct with a "
        "handle `successor_box`. Inputs on a grid, or a finite input set (roadmap M1.3).",
        "abstraction abstraction_refresh affine_bounds box_all_in box_dynamics msm_dynamics "
        "point_partition",
    ),
    (
        "Data-driven growth bounds (Ajeleye et al. 2023, roadmap M2.1)",
        "Finite abstractions of sampled continuous-time systems from data-driven growth "
        "bounds; the result has the fields of `abstraction`, so `safety` and `reach_avoid` "
        "take it.",
        "build_growth_bound_abstraction fit_growth_matrix growth_bound bias_term "
        "subcell_points lipschitz_bounds",
    ),
    (
        "Model-based growth bounds (Reissig et al. 2017)",
        "Grid abstractions from the growth bound of Reissig, Weber, Rungger 2017, Thm. VIII.5; "
        "the result has the fields of `abstraction`, so `safety` and `reach_avoid` take it.",
        "build_symbolic_abstraction lipschitz_growth_bound lipschitz_matrix",
    ),
    (
        "Mixed-monotone abstractions (Coogan and Arcak 2015)",
        "Box images from two evaluations of a decomposition function (Thm. 1) and the interval "
        "abstraction of Thm. 2; the result has the fields of `abstraction`, so `safety` and "
        "`reach_avoid` take it.",
        "build_mixed_monotone_abstraction mixed_monotone_box sign_stable_decomposition",
    ),
    (
        "Bounded-derivative abstraction of a known system (thesis Ch. 3)",
        "Box images from Jacobian bounds of any sign and exact values of the map (growth "
        "cones, eqs. (3.10)-(3.11)) and the grid abstraction; the result has the fields of "
        "`abstraction`, so `safety` and `reach_avoid` take it.",
        "build_jacobian_bound_abstraction jacobian_box",
    ),
    (
        "Embedding systems (Harapanahalli, Jafarpour and Coogan 2024)",
        "Interval arithmetic (natural inclusion functions), the inclusion functions of the "
        "source (natural, Jacobian-based, mixed Jacobian-based, closed-loop linear feedback "
        "with the corrected default, R-0035), from a decomposition function and from the "
        "thesis Ch. 3 box image; the embedding system in discrete and continuous time, its "
        "relation to the concrete system (`as_abstraction`, output inclusion, R-0034) and "
        "the grid route.",
        "Interval inclusion_function natural_inclusion jacobian_inclusion "
        "mixed_jacobian_inclusion mixed_jacobian_matrices linear_feedback_inclusion "
        "decomposition_inclusion jacobian_bound_inclusion embedding_system "
        "build_embedding_abstraction interval_pairs box_subsets",
    ),
    (
        "Interval reachability as successor oracles (TIRA; Meyer, Devonport and Arcak)",
        "Boxes containing the one-step (one-period) reachable set: monotone systems, mixed "
        "monotonicity from Jacobian bounds (discrete time, continuous time through the "
        "embedding system), sampled-data mixed monotonicity, growth bounds; and the grid "
        "abstraction of any oracle (feedback refinement).",
        "monotone_reachability mixed_monotone_reachability sampled_data_mixed_monotone "
        "growth_bound_reachability build_oracle_abstraction jacobian_bounds "
        "decomposition_points orthant_signs ode_flow sensitivity_bounds_interval "
        "sensitivity_bounds_sampled select_reachability_method",
    ),
    (
        "Reduced-order models (balanced truncation, Tran et al. 2017)",
        "Balanced truncation of a stable linear system, peak output error bounds (exact sums "
        "in discrete time; Tran et al. Thm. 3 and corrected Thm. 1 in continuous time) and "
        "the approximate bisimulation they give (`as_abstraction`, R-0030).",
        "balanced_truncation hankel_singular_values peak_error_bound tran2017_bound box_image",
    ),
    (
        "Control through a reduced model (R-0036)",
        "Balanced truncation around a steady state, the exact per-step range of the output "
        "error with an unmeasured disturbance (R-0036, Prop. 4), a grid of the reduced model, "
        "finite-horizon safety with step-indexed safe sets, and the controller that reads the "
        "plant once and then runs the reduced model as memory; the full-state comparison.",
        "steady_state balanced_reduction reduced_error_range state_range output_masks "
        "build_reduced_abstraction safety_horizon control_through_reduction full_state_horizon",
    ),
    ("Synthesis and closed loop", "", "safety reach_avoid controller_input simulate"),
    (
        "Specifications (roadmap MS.1)",
        "LTL formulas over named sets, their negation normal form, automata in the HOA "
        "format and conservative cell labels; see the Specifications guide.",
        "temporal_specification ltl_parse ltl_string ltl_nnf ltl_atoms ltl_literals "
        "ltl_evaluate ltl_holds hoa_read hoa_write automaton_step automaton_properties "
        "cell_labels label_mask",
    ),
    (
        "Core records (roadmap M1.1)",
        "Structs with a `type` field, the counterparts of `ddma.core` in Python: sets, time, "
        "systems, relations, guarantees and abstractions. The relation kinds are read from "
        "`relation_kinds.json`, the table Python reads too.",
        "box index_set finite_set union_set discrete_time continuous_time uncertainty "
        "system_record citation assumption claim guarantee overall_confidence is_conditional "
        "precision output_match metric deviation_range per_step "
        "witness interface relation relation_kind register_relation_kind register_transfer "
        "method_record abstraction_record compose as_abstraction refine check_relation "
        "model_guarantee controller_guarantee envelope_guarantee estimated_bounds_assumptions "
        "transition_data transition_arrays discrete_time_system continuous_time_system "
        "linear_system discretize sample_system sample_transitions set_valued_map",
    ),
    (
        "Safe envelopes without a grid",
        "",
        "monotone_envelope embedding_envelope envelope_contains envelope_input maximal_points "
        "max_min_cones",
    ),
    (
        "Assumption monitor",
        "Check data against the model's assumptions: the learning data before learning "
        "(`check_data`), new transitions while the system runs (`monitor*`).",
        "check_data monitor monitor_monotone monitor_for_model monitor_add monitor_check "
        "monitor_flush monitor_status monitor_data monitor_quarantine monitor_needed "
        "monitor_widen monitor_consistent monitor_reset monitor_report monitor_rebuild_index",
    ),
    (
        "Reinforcement learning",
        "Wrappers for environments in the form used by the Reinforcement Learning Toolbox "
        "(`rlFunctionEnv`).",
        "safe_step safe_reset",
    ),
    (
        "Threads, plotting and helpers",
        "",
        "set_num_threads get_num_threads plot_bounds plot_set seed",
    ),
]


def parse(path: Path):
    """(signature line, help text) of a MATLAB function file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    sig = next(ln for ln in lines if ln.startswith(("function", "classdef")))
    start = lines.index(sig) + 1
    help_lines = []
    for ln in lines[start:]:
        if not ln.lstrip().startswith("%"):
            break
        help_lines.append(re.sub(r"^\s*%", "", ln))
    # first line "%FIT Summary": drop the upper-case name, keep the summary
    if help_lines:
        help_lines[0] = re.sub(r"^[A-Z_0-9]+\s+", "", help_lines[0].strip())
    # common indentation of the remaining lines
    body = help_lines[1:]
    ind = min((len(b) - len(b.lstrip()) for b in body if b.strip()), default=0)
    body = [b[ind:] for b in body]
    first = help_lines[0] if help_lines else ""
    if first and not first.endswith("."):
        # the H1 line continues on the next lines: keep the text in one piece
        return sig, "", "\n".join([first] + body).rstrip()
    return sig, first, "\n".join(body).rstrip()


def write_page(src_dir: Path, out: Path) -> None:
    pkg = src_dir / "+ddma"
    have = {p.stem: p for p in pkg.glob("*.m")}
    listed = [n for _, _, names in GROUPS for n in names.split()]
    missing = sorted(set(have) - set(listed))
    unknown = sorted(set(listed) - set(have))
    if missing or unknown:
        raise RuntimeError(
            f"docs/_ext/matlab_api.py: functions not listed {missing}, listed but absent {unknown}"
        )
    md = [
        "# MATLAB",
        "",
        "The `+ddma` package in `matlab/`. Functions work on structs (`S = ddma.fit(...)`,",
        "`A = ddma.abstraction(...)`). Below each signature is the function's help text, as",
        "`help ddma.<name>` shows it in MATLAB. Run `build_mex` once to use the compiled",
        "kernels; without it the `.m` code gives the same results.",
        "",
        "Each function's Python counterpart is listed in {doc}`../guides/parity`.",
        "",
    ]
    for title, intro, names in GROUPS:
        md += [f"## {title}", ""]
        if intro:
            md += [intro, ""]
        for name in names.split():
            sig, summary, body = parse(have[name])
            md += [f"(matlab-{name})=", f"### `ddma.{name}`", ""]
            if summary:
                md += [summary, ""]
            md += ["```matlab", sig, "```", ""]
            if body:
                md += ["```text", body, "```", ""]
    text = "\n".join(md)
    if not out.exists() or out.read_text(encoding="utf-8") != text:
        out.write_text(text, encoding="utf-8")


def _on_init(app):
    write_page(Path(app.config.matlab_src_dir), Path(app.srcdir) / "api" / "matlab.md")


def setup(app):
    app.add_config_value("matlab_src_dir", "", "env")
    app.connect("builder-inited", _on_init)
    return {"parallel_read_safe": True}
