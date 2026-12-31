"""Check that the examples and paper reproductions still print the same numbers.

Every script below is run, its output is normalized (timings and file paths are masked)
and compared line by line with the reference in ``reproductions/expected/``. A change in
any reported number (safe-set percentage, violation count, mu value, ...) is a failure.

Run:
    python reproductions/check_numbers.py            # quick set, about 30 min
    python reproductions/check_numbers.py --full     # everything, about 4 h
    python reproductions/check_numbers.py --full --part 2/8   # the second of 8 parts (CI)
    python reproductions/check_numbers.py --matlab   # MATLAB examples in Octave (MEX built)
    python reproductions/check_numbers.py --only tac_acc l4dc_acc
    python reproductions/check_numbers.py --full --update   # after an intended change

After ``--update``, review ``git diff reproductions/expected`` before committing: the diff
shows exactly which reported numbers changed.

The Python scripts run from a temporary copy of ``examples/`` and ``reproductions/``, so
figures and result files in the repository are not touched. The RL demo
(``examples/rl_safety_filter.py``) is not included: its numbers depend on the PyTorch
version and it takes over an hour.
"""

import argparse
import difflib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = ROOT / "reproductions" / "expected"

# name: (command relative to the run folder, tier). Tier "quick" runs by default
# (CI, every push), "full" only with --full, "matlab" only with --matlab.
CHECKS = {
    "scalar_map": (["examples/scalar_map.py"], "quick"),
    "bounded_derivative_map": (["examples/bounded_derivative_map.py"], "quick"),
    "adaptive_cruise_control": (["examples/adaptive_cruise_control.py"], "quick"),
    "lazy_synthesis": (["examples/lazy_synthesis.py"], "quick"),
    "envelope_nonlinear": (["examples/envelope_nonlinear.py"], "quick"),
    "envelope_room_cooling": (["examples/envelope_room_cooling.py"], "quick"),
    "assumption_monitor": (["examples/assumption_monitor.py", "--no-plot"], "quick"),
    "l4dc_acc": (["reproductions/l4dc_acc.py"], "quick"),
    "tac_acc": (["reproductions/tac_acc.py"], "quick"),
    "adhs_acc": (["reproductions/adhs_acc.py"], "quick"),
    "adhs_script_params": (["reproductions/adhs_script_params.py"], "quick"),
    "ifac_embeddings_lv": (["reproductions/ifac_embeddings_lv.py"], "quick"),
    "ifac2026_acc_invariant": (["reproductions/ifac2026_acc_invariant.py"], "quick"),
    "ifac_embeddings_chain": (["reproductions/ifac_embeddings_chain.py"], "quick"),
    "lcss2023_ajeleye": (["reproductions/lcss2023_ajeleye.py"], "quick"),
    "l4dc2023_banse": (["reproductions/l4dc2023_banse.py", "--no-plot"], "full"),
    "lcss2023_lavaei": (["reproductions/lcss2023_lavaei.py"], "quick"),
    "lcss2023_lavaei_random": (["reproductions/lcss2023_lavaei_random.py"], "quick"),
    "nahs2024_majumdar_quick": (["reproductions/nahs2024_majumdar.py", "--quick"], "quick"),
    "nahs2024_majumdar": (["reproductions/nahs2024_majumdar.py"], "full"),
    "nahs2024_kazemi": (["reproductions/nahs2024_kazemi.py"], "quick"),
    "tac2017_reissig": (["reproductions/tac2017_reissig.py"], "quick"),
    "tac2018_meyer": (["reproductions/tac2018_meyer.py"], "quick"),
    "tac2018_meyer_full": (["reproductions/tac2018_meyer.py", "--full"], "full"),
    "siads2013_soudjani": (["reproductions/siads2013_soudjani.py"], "full"),
    "siads2013_soudjani_modes": (["reproductions/siads2013_soudjani_modes.py"], "full"),
    "tac2014_zamani": (["reproductions/tac2014_zamani.py"], "full"),
    "tac2025_jafarpour": (["reproductions/tac2025_jafarpour.py"], "full"),
    "tac2015_lahijanian": (["reproductions/tac2015_lahijanian.py"], "full"),
    "lcss2022_adams": (["reproductions/lcss2022_adams.py"], "full"),
    "lcss2023_reed": (["reproductions/lcss2023_reed.py"], "full"),
    "lcss2023_reed_table": (["reproductions/lcss2023_reed.py", "--table"], "full"),
    "neus2025_nadali": (["reproductions/neus2025_nadali.py"], "full"),
    "lcss2023_skovbekk": (["reproductions/lcss2023_skovbekk.py"], "full"),
    "book2009_tabuada_behaviours": (["reproductions/book2009_tabuada_behaviours.py"], "quick"),
    "book2017_bertsekas_inventory": (
        ["reproductions/book2017_bertsekas_inventory.py"],
        "quick",
    ),
    "tac2006_tabuada": (["reproductions/tac2006_tabuada.py"], "quick"),
    "tac2009_julius": (["reproductions/tac2009_julius.py", "--no-plot"], "quick"),
    "tac2004_vanderschaft": (["reproductions/tac2004_vanderschaft.py"], "quick"),
    "cdc2017_kopetzki": (["reproductions/cdc2017_kopetzki.py"], "quick"),
    "nahs2025_gracia": (["reproductions/nahs2025_gracia.py"], "quick"),
    "nahs2025_gracia_full": (["reproductions/nahs2025_gracia.py", "--full"], "full"),
    "l4dc2025_gracia": (["reproductions/l4dc2025_gracia.py"], "quick"),
    "l4dc2025_gracia_full": (["reproductions/l4dc2025_gracia.py", "--full"], "full"),
    "hscc2023_delimpaltadakis": (
        ["reproductions/hscc2023_delimpaltadakis.py", "--no-plot"],
        "quick",
    ),
    "jair2023_badings": (["reproductions/jair2023_badings.py"], "quick"),
    "qest2023_rickard": (["reproductions/qest2023_rickard.py"], "full"),
    "qest2023_rickard_quick": (["reproductions/qest2023_rickard.py", "--quick"], "quick"),
    "qest2023_rickard_sizes": (["reproductions/qest2023_rickard.py", "--sizes"], "full"),
    "tac2021_laurenti": (["reproductions/tac2021_laurenti.py"], "quick"),
    "tac2021_laurenti_table": (["reproductions/tac2021_laurenti.py", "--table"], "full"),
    "lcss2024_coppola": (["reproductions/lcss2024_coppola.py"], "quick"),
    "jair2023_badings_sizes": (["reproductions/jair2023_badings.py", "--sizes"], "full"),
    "aaai2023_badings": (["reproductions/aaai2023_badings.py"], "quick"),
    "aaai2023_badings_full": (["reproductions/aaai2023_badings.py", "--full"], "full"),
    "hscc2025_mathiesen": (["reproductions/hscc2025_mathiesen.py"], "quick"),
    "hscc2025_mathiesen_full": (["reproductions/hscc2025_mathiesen.py", "--full"], "full"),
    "concur2015_soudjani": (["reproductions/concur2015_soudjani.py"], "quick"),
    "arxiv2026_nazeri_factored": (["reproductions/arxiv2026_nazeri_factored.py"], "quick"),
    "arxiv2026_nazeri_factored_full": (
        ["reproductions/arxiv2026_nazeri_factored.py", "--full"],
        "full",
    ),
    "l4dc2025_nazeri": (["reproductions/l4dc2025_nazeri.py"], "quick"),
    "l4dc2025_nazeri_full": (
        ["reproductions/l4dc2025_nazeri.py", "--full", "--no-plot"],
        "full",
    ),
    "iclr2027_nazeri": (["reproductions/iclr2027_nazeri.py"], "quick"),
    "iclr2027_nazeri_full": (["reproductions/iclr2027_nazeri.py", "--full"], "full"),
    "tac2023_alanwar": (["reproductions/tac2023_alanwar.py"], "quick"),
    "tac2023_alanwar_full": (["reproductions/tac2023_alanwar.py", "--full"], "full"),
    "tcns2018_sharifikolarijani": (["reproductions/tcns2018_sharifikolarijani.py"], "quick"),
    "arxiv2023_ding": (["reproductions/arxiv2023_ding.py"], "quick"),
    "arxiv2025_mathiesen": (["reproductions/arxiv2025_mathiesen.py"], "quick"),
    "automatica2022_hashimoto": (["reproductions/automatica2022_hashimoto.py"], "quick"),
    "automatica2022_hashimoto_full": (
        ["reproductions/automatica2022_hashimoto.py", "--full"],
        "full",
    ),
    "arxiv2026_aitsi": (["reproductions/arxiv2026_aitsi.py"], "quick"),
    "arxiv2026_aitsi_robot": (["reproductions/arxiv2026_aitsi.py", "--robot"], "full"),
    "arxiv2026_riccardi": (["reproductions/arxiv2026_riccardi.py"], "quick"),
    "arxiv2026_riccardi_full": (["reproductions/arxiv2026_riccardi.py", "--full"], "full"),
    "tac2025_skovbekk": (["reproductions/tac2025_skovbekk.py"], "quick"),
    "tac2025_skovbekk_full": (["reproductions/tac2025_skovbekk.py", "--full"], "full"),
    "tecs2023_majumdar": (["reproductions/tecs2023_majumdar.py"], "quick"),
    "tecs2023_majumdar_full": (["reproductions/tecs2023_majumdar.py", "--full"], "full"),
    "arxiv2024_nadali": (["reproductions/arxiv2024_nadali.py"], "quick"),
    "aaai2022_delgrange": (["reproductions/aaai2022_delgrange.py"], "quick"),
    "iclr2023_delgrange": (["reproductions/iclr2023_delgrange.py"], "quick"),
    "cav2024_abate": (["reproductions/cav2024_abate.py"], "quick"),
    "cav2024_abate_full": (["reproductions/cav2024_abate.py", "--full"], "full"),
    "cav2025_abate": (["reproductions/cav2025_abate.py"], "quick"),
    "cav2025_abate_full": (["reproductions/cav2025_abate.py", "--full"], "full"),
    "neurips2022_abate": (["reproductions/neurips2022_abate.py"], "quick"),
    "arxiv2025_reed": (["reproductions/arxiv2025_reed.py"], "quick"),
    "arxiv2025_reed_full": (["reproductions/arxiv2025_reed.py", "--full"], "full"),
    "neurips2022_abate_full": (["reproductions/neurips2022_abate.py", "--full"], "full"),
    "qest2023_edwards": (["reproductions/qest2023_edwards.py"], "quick"),
    "qest2023_edwards_full": (["reproductions/qest2023_edwards.py", "--full"], "full"),
    "acc2024_yang": (["reproductions/acc2024_yang.py"], "quick"),
    "tac2023_alanwar_measurement_noise": (
        ["reproductions/tac2023_alanwar_measurement_noise.py"],
        "quick",
    ),
    "tac2023_alanwar_measurement_noise_full": (
        ["reproductions/tac2023_alanwar_measurement_noise.py", "--full"],
        "full",
    ),
    "tac2023_alanwar_polynomial": (["reproductions/tac2023_alanwar_polynomial.py"], "quick"),
    "tac2023_alanwar_polynomial_full": (
        ["reproductions/tac2023_alanwar_polynomial.py", "--full"],
        "full",
    ),
    "cdc2024_farjadnia": (["reproductions/cdc2024_farjadnia.py"], "quick"),
    "tac2023_alanwar_lipschitz": (["reproductions/tac2023_alanwar_lipschitz.py"], "quick"),
    "history_thermal": (["examples/history_thermal.py"], "quick"),
    "tac2017_reissig_patrol": (["reproductions/tac2017_reissig_patrol.py"], "quick"),
    "tac2019_reissig_optimal": (["reproductions/tac2019_reissig_optimal.py"], "quick"),
    "tac2019_reissig_examples_quick": (
        ["reproductions/tac2019_reissig_examples.py", "--quick", "--no-plot"],
        "quick",
    ),
    "tac2019_reissig_examples": (
        ["reproductions/tac2019_reissig_examples.py", "--full", "--no-plot"],
        "full",
    ),
    "adhs2024_online_mpc_quick": (
        ["reproductions/adhs2024_online_mpc.py", "--quick", "--no-plot"],
        "quick",
    ),
    "adhs2024_online_mpc": (["reproductions/adhs2024_online_mpc.py", "--no-plot"], "full"),
    "online_control_compare_quick": (
        ["reproductions/online_control_compare.py", "--quick", "--no-plot"],
        "quick",
    ),
    "online_control_compare": (
        ["reproductions/online_control_compare.py", "--no-plot"],
        "full",
    ),
    "tac2012_yordanov": (["reproductions/tac2012_yordanov.py"], "full"),
    "tac2008_kloetzer": (["reproductions/tac2008_kloetzer.py"], "quick"),
    "tac2017_reissig_patrol_compare": (
        ["reproductions/tac2017_reissig_patrol.py", "--compare"],
        "full",
    ),
    "hscc2015_coogan": (["reproductions/hscc2015_coogan.py"], "quick"),
    "hscc2015_coogan_synthesis": (["reproductions/hscc2015_coogan_synthesis.py"], "quick"),
    "hscc2015_coogan_synthesis_grids": (
        ["reproductions/hscc2015_coogan_synthesis.py", "--grids"],
        "full",
    ),
    "adhs2024_immrax": (["reproductions/adhs2024_immrax.py"], "quick"),
    "thesis_ch3_model": (["reproductions/thesis_ch3_model.py"], "quick"),
    "deds2017_tran_quick": (["reproductions/deds2017_tran.py", "--quick"], "quick"),
    "hscc2019_tira": (["reproductions/hscc2019_tira.py"], "quick"),
    "book2021_meyer_vessel": (["reproductions/book2021_meyer_vessel.py"], "quick"),
    "cdc2021_devonport": (["reproductions/cdc2021_devonport.py"], "quick"),
    "automatica2026_coppola": (["reproductions/automatica2026_coppola.py"], "full"),
    "nfm2024_sibai": (["reproductions/nfm2024_sibai.py"], "full"),
    "nfm2024_sibai_table1": (["reproductions/nfm2024_sibai_table1.py", "--full"], "full"),
    "cdc2025_janssens": (["reproductions/cdc2025_janssens.py"], "full"),
    "cdc2025_janssens_pendulum": (["reproductions/cdc2025_janssens.py", "--pendulum"], "quick"),
    "nahs2016_liu": (["reproductions/nahs2016_liu.py"], "quick"),
    "nahs2016_liu_delay": (["reproductions/nahs2016_liu_delay.py"], "quick"),
    "hscc2020_majumdar": (["reproductions/hscc2020_majumdar.py"], "full"),
    "pendulum_bounded_derivatives": (["examples/pendulum_bounded_derivatives.py"], "full"),
    "tac_overapproximation": (["reproductions/tac_overapproximation.py"], "full"),
    "thesis_ch3": (["reproductions/thesis_ch3.py"], "full"),
    "tac_lorenz_w50": (["reproductions/tac_lorenz.py"], "full"),
    "tac_lorenz_w1": (["reproductions/tac_lorenz.py", "--w-weight", "1"], "full"),
    "deds2017_tran": (["reproductions/deds2017_tran.py"], "full"),
    "hscc2019_tira_full": (["reproductions/hscc2019_tira.py", "--full"], "full"),
    "automatica2007_girard": (["reproductions/automatica2007_girard.py"], "full"),
    "automatica2009_girard": (["reproductions/automatica2009_girard.py"], "full"),
    "ijc2018_megawati": (["reproductions/ijc2018_megawati.py"], "quick"),
    "automatica2008_pola": (["reproductions/automatica2008_pola.py"], "full"),
    "sicon2017_haesaert": (["reproductions/sicon2017_haesaert.py"], "quick"),
    "automatica2022_vanhuijgevoort_quick": (
        ["reproductions/automatica2022_vanhuijgevoort.py"],
        "quick",
    ),
    "automatica2022_vanhuijgevoort": (
        ["reproductions/automatica2022_vanhuijgevoort.py", "--full"],
        "full",
    ),
    "nahs2021_lavaei": (["reproductions/nahs2021_lavaei.py"], "quick"),
    "nahs2021_lavaei_full": (["reproductions/nahs2021_lavaei.py", "--full"], "full"),
    "five_rooms": (["examples/five_rooms.py"], "quick"),
    "tac2024_schoen_quick": (["reproductions/tac2024_schoen.py"], "quick"),
    "tac2024_schoen": (["reproductions/tac2024_schoen.py", "--full"], "full"),
    "arxiv2025_coppola_quick": (["reproductions/arxiv2025_coppola.py"], "quick"),
    "arxiv2025_coppola": (["reproductions/arxiv2025_coppola.py", "--full"], "full"),
    "tac2021_dutreix_quick": (["reproductions/tac2021_dutreix.py", "--quick"], "quick"),
    "tac2021_dutreix": (["reproductions/tac2021_dutreix.py"], "full"),
    "nahs2022_dutreix_quick": (["reproductions/nahs2022_dutreix.py", "--quick"], "quick"),
    "nahs2022_dutreix": (["reproductions/nahs2022_dutreix.py"], "full"),
    "sicon2009_pola": (["reproductions/sicon2009_pola.py"], "quick"),
    "sicon2009_reis": (["reproductions/sicon2009_reis.py"], "quick"),
    "lcss2021_apazaperez": (["reproductions/lcss2021_apazaperez.py"], "quick"),
    "cdc2021_apazaperez": (["reproductions/cdc2021_apazaperez.py", "--no-plot"], "quick"),
    "cdc2025_monir": (["reproductions/cdc2025_monir.py"], "quick"),
    "cdc2026_makdesi": (["reproductions/cdc2026_makdesi.py", "--no-plot"], "quick"),
    "acc2024_dogadin": (["reproductions/acc2024_dogadin.py"], "quick"),
    "arxiv2024_samari": (["reproductions/arxiv2024_samari.py"], "quick"),
    "arxiv2025_oumer": (["reproductions/arxiv2025_oumer.py"], "full"),
    "jdea2014_giesl": (["reproductions/jdea2014_giesl.py"], "quick"),
    "arxiv2025_serry": (["reproductions/arxiv2025_serry.py"], "quick"),
    "arxiv2016_bobiti": (["reproductions/arxiv2016_bobiti.py"], "quick"),
    "tacas2019_majumdar": (["reproductions/tacas2019_majumdar.py"], "quick"),
    "automatica2026_rickard": (["reproductions/automatica2026_rickard.py"], "full"),
    "arxiv2024_aminzadeh": (["reproductions/arxiv2024_aminzadeh.py"], "quick"),
    "arxiv2026_basu": (["reproductions/arxiv2026_basu.py"], "quick"),
    "hscc2026_wu_quick": (["reproductions/hscc2026_wu.py", "--quick"], "quick"),
    "hscc2026_wu": (["reproductions/hscc2026_wu.py"], "full"),
    "ecp2025_gunasingam": (["reproductions/ecp2025_gunasingam.py"], "quick"),
    "automatica2026_mazouz": (["reproductions/automatica2026_mazouz.py"], "full"),
    "hscc2020_jagtap": (["reproductions/hscc2020_jagtap.py"], "quick"),
    "neus2026_wooding": (["reproductions/neus2026_wooding.py"], "quick"),
    "arxiv2026_dinh": (["reproductions/arxiv2026_dinh.py"], "quick"),
    "ecc2019_eqtami": (["reproductions/ecc2019_eqtami.py"], "quick"),
    "arxiv2023_saoud": (["reproductions/arxiv2023_saoud.py", "--no-plot"], "quick"),
    "ifac2026_certificates": (["reproductions/ifac2026_certificates.py"], "quick"),
    "tac2021_saoud": (["reproductions/tac2021_saoud.py", "--no-plot"], "quick"),
    "ojcsys2023_lavaei": (["reproductions/ojcsys2023_lavaei.py"], "quick"),
    "aaai2024_kazemi": (["reproductions/aaai2024_kazemi.py"], "quick"),
    "rooms_with_promises": (["examples/rooms_with_promises.py"], "quick"),
    "cdc2025_samari": (["reproductions/cdc2025_samari.py"], "quick"),
    "tac2023_burohman": (["reproductions/tac2023_burohman.py"], "quick"),
    "arxiv2026_luetzow": (["reproductions/arxiv2026_luetzow.py"], "quick"),
    "arxiv2026_luetzow_full": (["reproductions/arxiv2026_luetzow.py", "--full"], "full"),
    "tac2026_luetzow": (["reproductions/tac2026_luetzow.py"], "quick"),
    "tac2026_luetzow_full": (["reproductions/tac2026_luetzow.py", "--full"], "full"),
    "l4dc2025_samari": (["reproductions/l4dc2025_samari.py"], "quick"),
    "jdeds2017_zamani": (["reproductions/jdeds2017_zamani.py"], "quick"),
    "acta2020_girard_quick": (["reproductions/acta2020_girard.py", "--quick"], "quick"),
    "acta2020_girard": (["reproductions/acta2020_girard.py"], "full"),
    "tac2026_samari": (["reproductions/tac2026_samari.py"], "quick"),
    "tac2025_heinlein": (["reproductions/tac2025_heinlein.py"], "quick"),
    "tac2025_heinlein_full": (["reproductions/tac2025_heinlein.py", "--full"], "full"),
    "tac2012_besselink": (["reproductions/tac2012_besselink.py"], "quick"),
    "rnc2015_pola": (["reproductions/rnc2015_pola.py"], "quick"),
    "automatica2019_swikir": (["reproductions/automatica2019_swikir.py"], "quick"),
    "tcns2021_saoud": (["reproductions/tcns2021_saoud.py"], "quick"),
    "tac2020_kawano": (["reproductions/tac2020_kawano.py"], "quick"),
    "ifac2024_aspeel": (["reproductions/ifac2024_aspeel.py"], "quick"),
    "hscc2020_ghasemi": (["reproductions/hscc2020_ghasemi.py"], "quick"),
    "hscc2020_ghasemi_full": (["reproductions/hscc2020_ghasemi.py", "--full"], "full"),
    "automatica2021_saoud": (["reproductions/automatica2021_saoud.py"], "quick"),
    "arxiv2026_niu": (["reproductions/arxiv2026_niu.py"], "quick"),
    "cyphy2019_lecoent": (["reproductions/cyphy2019_lecoent.py"], "quick"),
    "tac2024_pirastehzad": (["reproductions/tac2024_pirastehzad.py"], "quick"),
    "tac2026_pirastehzad": (["reproductions/tac2026_pirastehzad.py"], "quick"),
    "tac2010_girard": (["reproductions/tac2010_girard.py"], "quick"),
    "automatica2012_girard": (["reproductions/automatica2012_girard.py"], "quick"),
    "tac2012_zamani": (["reproductions/tac2012_zamani.py"], "quick"),
    "hscc2024_calbert": (["reproductions/hscc2024_calbert.py"], "quick"),
    "arxiv2018_kim_quick": (["reproductions/arxiv2018_kim.py", "--quick"], "quick"),
    "arxiv2018_kim": (["reproductions/arxiv2018_kim.py"], "full"),
    "tcns2018_zamani": (["reproductions/tcns2018_zamani.py"], "quick"),
    "tcns2018_zamani_network": (["reproductions/tcns2018_zamani_network.py"], "quick"),
    "adhs2021_yang": (["reproductions/adhs2021_yang.py"], "quick"),
    "finished_controllers": (["examples/finished_controllers.py"], "quick"),
    "measured_controllers": (["examples/measured_controllers.py"], "quick"),
    "late_readings_car": (["examples/late_readings_car.py"], "quick"),
    "changing_system": (["examples/changing_system.py"], "quick"),
    "short_delay_car": (["examples/short_delay_car.py"], "quick"),
    "short_delay_cruise": (["examples/short_delay_cruise.py"], "full"),
    "hscc2021_gleizer": (["reproductions/hscc2021_gleizer.py"], "quick"),
    "hscc2021_gleizer_full": (["reproductions/hscc2021_gleizer.py", "--full"], "full"),
    "acc2004_dubljevic": (["reproductions/acc2004_dubljevic.py"], "quick"),
    "adhs2018_kido": (["reproductions/adhs2018_kido.py"], "quick"),
    "cdc2019_liu": (["reproductions/cdc2019_liu.py"], "quick"),
    "cdc2019_liu_full": (["reproductions/cdc2019_liu.py", "--full"], "full"),
    "tac2012_girard": (["reproductions/tac2012_girard.py"], "quick"),
    "tac2012_girard_full": (["reproductions/tac2012_girard.py", "--full"], "full"),
    "acta2007_asarin": (["reproductions/acta2007_asarin.py"], "quick"),
    "acta2007_asarin_full": (["reproductions/acta2007_asarin.py", "--full"], "full"),
    "tcs1994_alur": (["reproductions/tcs1994_alur.py"], "quick"),
    "tac2017_lesser": (["reproductions/tac2017_lesser.py"], "quick"),
    "uai2022_andriushchenko": (["reproductions/uai2022_andriushchenko.py"], "quick"),
    "arxiv2023_badings_filter": (
        ["reproductions/arxiv2023_badings_filter.py", "--short"],
        "quick",
    ),
    "arxiv2023_badings_filter_full": (["reproductions/arxiv2023_badings_filter.py"], "full"),
    "sttt2006_behrmann": (["reproductions/sttt2006_behrmann.py"], "quick"),
    "sttt2006_behrmann_full": (["reproductions/sttt2006_behrmann.py", "--full"], "full"),
    "tcad2024_habeeb": (["reproductions/tcad2024_habeeb.py"], "quick"),
    "tcad2024_habeeb_full": (["reproductions/tcad2024_habeeb.py", "--full"], "full"),
    "hscc2018_hsu": (["reproductions/hscc2018_hsu.py"], "full"),
    "automatica2022_ivanova": (["reproductions/automatica2022_ivanova.py"], "quick"),
    "arxiv2026_saoud": (["reproductions/arxiv2026_saoud.py"], "quick"),
    "ccta2026_makdesi": (["reproductions/ccta2026_makdesi.py"], "quick"),
    "tac2017_weber": (["reproductions/tac2017_weber.py"], "quick"),
    "tac2020_nilsson_quick": (["reproductions/tac2020_nilsson.py", "--quick"], "quick"),
    "tac2020_nilsson": (["reproductions/tac2020_nilsson.py"], "full"),
    "girard2007_own_data_quick": (["reproductions/girard2007_own_data.py", "--quick"], "quick"),
    "girard2007_own_data": (["reproductions/girard2007_own_data.py"], "full"),
    "tac2021_bujarbaruah": (["reproductions/tac2021_bujarbaruah.py"], "quick"),
    "tac2021_bujarbaruah_full": (
        ["reproductions/tac2021_bujarbaruah.py", "--runs", "100"],
        "full",
    ),
}
MATLAB = [
    "scalar_map",
    "bounded_derivative_map",
    "acc_safety_filter",
    "lazy_synthesis",
    "pendulum_bounded_derivatives",
    "online_refinement",
    "rl_safety_filter",
    "assumption_monitor",
    "envelope_room_cooling",
    "envelope_nonlinear",
]
for _m in MATLAB:
    CHECKS[f"matlab_{_m}"] = (_m, "matlab")


# Checks whose last printed digit depends on the processor: a local search or a linear program
# with several best answers ends elsewhere when the linear algebra rounds differently (seen with
# OPENBLAS_CORETYPE=Haswell, Sandybridge, Zen). Decimal numbers may differ by this much, absolute
# or relative to the reference; whole numbers and the text must still be equal.
# A third number is the slack of percentages, in points, and never more than a tenth of the distance
# to 0 % and to 100 %: a share that is 0 or 100 %, as in a claim about a bound, must stay so.
# automatica2009_girard: many matrices M give the best gain, and the solver returns another one on
# another processor; the bound on the input depends on M (103.29 to 103.31, 6496.7 to 6498.2).
# lcss2023_reed: the likelihood of the deep kernels is nearly flat at its top; the share of
# points inside a very narrow band moves with the place where the search ends (53.9 % or 56 %).
TOLERANCE = {
    "lcss2023_reed": (0.0015, 0.03, 3.0),
    "automatica2026_rickard": (0.012, 0.0),  # best vertex of a linear program
    "lcss2023_reed_table": (0.0015, 0.03, 3.0),
    "automatica2009_girard": (0.0, 2e-4),
    "arxiv2026_luetzow": (0.015, 0.02),
    "arxiv2026_luetzow_full": (0.015, 0.02),
    "tac2026_luetzow": (0.015, 0.02),
    "tac2026_luetzow_full": (0.015, 0.02),
    "tcad2024_habeeb": (0.011, 0.05),  # short training of networks
    "tcad2024_habeeb_full": (0.011, 0.05),
    "tac2012_besselink": (0.0, 0.001),  # the last of four printed digits
    "hscc2026_wu_quick": (0.003, 0.01),  # shares of 3,000 points inside a set from a solver
    "hscc2026_wu": (0.003, 0.01),
}

# Seconds of the slow checks on GitHub's machines (nightly run of 2026-12-24, 60 s and more). Only
# used to give the parts of ``--part`` about the same length: a missing or old number makes one part
# longer, and never drops a check.
SECONDS = {
    "tecs2023_majumdar_full": 1307,
    "arxiv2026_luetzow_full": 1063,
    "l4dc2025_nazeri_full": 948,
    "l4dc2025_gracia_full": 912,
    "thesis_ch3": 730,
    "tac2025_heinlein_full": 630,
    "nfm2024_sibai_table1": 564,
    "arxiv2026_riccardi_full": 470,
    "tac2020_nilsson": 444,
    "tac2021_bujarbaruah_full": 233,
    "tac_overapproximation": 366,
    "arxiv2026_nazeri_factored_full": 348,
    "tac2024_schoen": 298,
    "automatica2022_hashimoto_full": 253,
    "online_control_compare": 203,
    "aaai2023_badings_full": 202,
    "hscc2026_wu": 190,
    "nahs2025_gracia_full": 184,
    "cav2025_abate": 183,
    "adhs2024_online_mpc": 180,
    "hscc2025_mathiesen_full": 177,
    "qest2023_edwards_full": 173,
    "tcad2024_habeeb_full": 172,
    "hscc2020_ghasemi_full": 169,
    "lcss2023_reed_table": 168,
    "cav2025_abate_full": 167,
    "iclr2027_nazeri_full": 156,
    "cdc2025_janssens": 152,
    "hscc2018_hsu": 151,
    "tac2012_yordanov": 141,
    "tac2026_luetzow_full": 135,
    "arxiv2025_coppola": 130,
    "arxiv2018_kim": 126,
    "neurips2022_abate_full": 118,
    "tac2023_alanwar_measurement_noise_full": 116,
    "arxiv2025_reed_full": 107,
    "tac2023_alanwar_full": 93,
    "tac2018_meyer_full": 93,
    "tac2019_reissig_examples": 85,
    "automatica2022_vanhuijgevoort": 77,
    "qest2023_rickard": 73,
    "tac2021_laurenti_table": 70,
    "tac2017_reissig_patrol_compare": 69,
    "girard2007_own_data": 67,
    "arxiv2026_aitsi_robot": 64,
    "automatica2026_coppola": 62,
    "lcss2023_reed": 60,
    "automatica2026_rickard": 90,
}
OTHER_SECONDS = 20  # a check that is not in the table


def part_of(names, i, n):
    """Part ``i`` of ``n`` (from 1) of the checks: each check, the slowest first, goes to the part
    with the least work so far. The parts together hold every check exactly once."""
    load, part = [0] * n, {}
    for name in sorted(names, key=lambda c: (-SECONDS.get(c, OTHER_SECONDS), c)):
        k = load.index(min(load))
        load[k] += SECONDS.get(name, OTHER_SECONDS)
        part[name] = k + 1
    return [name for name in names if part[name] == i]


def _part(text):
    """The argument ``i/n`` of ``--part`` as two numbers."""
    match = re.fullmatch(r"(\d+)/(\d+)", text)
    if not match or not 1 <= int(match[1]) <= int(match[2]):
        raise argparse.ArgumentTypeError(f"{text!r} is not i/n with 1 <= i <= n")
    return int(match[1]), int(match[2])


def same(got, ref, tolerance=None):
    """Is the output the reference, up to the tolerance of decimal numbers: absolute, relative and
    (optional) in points for percentages (at most a tenth of the distance to 0 % and 100 %)?"""
    if got == ref or tolerance is None:
        return got == ref
    number = r"(\d+\.\d*(?:e[-+]?\d+)?)"
    a, b = (re.split(number, t) for t in (got, ref))
    if len(a) != len(b):
        return False
    absolute, relative = tolerance[:2]
    for i, (x, y) in enumerate(zip(a, b)):
        if i % 2 == 0:
            if x.split() != y.split():
                return False
            continue
        slack = relative * float(y)
        if "e" not in x + y:
            slack = max(slack, absolute)
            if len(tolerance) == 3 and b[i + 1].startswith("%"):
                slack = min(tolerance[2], 0.1 * min(float(y), 100 - float(y)))
        if abs(float(x) - float(y)) > slack * (1 + 1e-9):
            return False
    return True


def normalize(text):
    """Mask what legitimately changes between runs: timings, file paths, Octave banners."""
    out = []
    for line in text.splitlines():
        if "X11 DISPLAY" in line or "disabling GUI features" in line:
            continue
        line = re.sub(r"(/[\w.\-]+)+/[\w.\-]*", "<path>", line)
        # lines of measured times in other units (a share of steps over a period, ...)
        if line.startswith("(timing) "):
            line = re.sub(r"\d+(\.\d+)?(e[-+]?\d+)?", "<t>", line)
        # simulated time ("t = 75.0 s") is a result, not a timing: protect it
        line = re.sub(r"t =\s+(-?[\d.]+) s\b", r"t=\1sec", line)
        line = re.sub(r"\d+(\.\d+)? / \d+(\.\d+)? / \d+(\.\d+)?", "<t> / <t> / <t>", line)
        # timing columns of the pendulum table (model, abstraction, safety, then the %)
        line = re.sub(
            r"^(\w+)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+(?=[\d.]+\s?%)", r"\1  <t> <t> <t>  ", line
        )
        line = re.sub(r"\b\d+(\.\d+)?(e[-+]?\d+)?\s?(s|ms|µs|us)\b", "<t>", line)
        out.append(line.rstrip())
    while out and not out[-1]:
        out.pop()
    return "\n".join(out) + "\n"


def run_python(cmd, workdir, env):
    return subprocess.run(
        [sys.executable, *cmd], cwd=workdir, env=env, capture_output=True, text=True
    )


def run_matlab(example, env):
    pre = "K = 20; " if example == "lazy_synthesis" else ""  # as in CI
    expr = f"set(0,'defaultfigurevisible','off'); {pre}run examples/{example}"
    return subprocess.run(
        ["octave", "--no-gui", "--eval", expr],
        cwd=ROOT / "matlab",
        env=env,
        capture_output=True,
        text=True,
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--full", action="store_true", help="also the slow reproductions (~4 h)")
    ap.add_argument("--matlab", action="store_true", help="the MATLAB examples in Octave instead")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="run these checks only")
    ap.add_argument("--part", type=_part, metavar="i/n", help="only part i of n of these checks")
    ap.add_argument("--update", action="store_true", help="write the outputs as the new references")
    a = ap.parse_args()

    if a.only:
        unknown = set(a.only) - set(CHECKS)
        if unknown:
            ap.error(
                f"unknown check(s): {', '.join(sorted(unknown))}; choose from {', '.join(CHECKS)}"
            )
        names = a.only
    elif a.matlab:
        names = [n for n, (_, t) in CHECKS.items() if t == "matlab"]
    else:
        names = [n for n, (_, t) in CHECKS.items() if t == "quick" or (a.full and t == "full")]

    if a.part:
        total, names = len(names), part_of(names, *a.part)
        print(f"part {a.part[0]} of {a.part[1]}: {len(names)} of {total} checks", flush=True)

    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0")
    EXPECTED.mkdir(exist_ok=True)
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ("examples", "reproductions"):
            skip = shutil.ignore_patterns("results", "expected", "__pycache__")
            shutil.copytree(ROOT / d, tmp / d, ignore=skip)
        (tmp / "docs" / "figures").mkdir(parents=True)
        for name in names:
            cmd, tier = CHECKS[name]
            t0 = time.perf_counter()
            res = run_matlab(cmd, env) if tier == "matlab" else run_python(cmd, tmp, env)
            dt = time.perf_counter() - t0
            got = normalize(res.stdout)
            ref_file = EXPECTED / f"{name}.txt"
            rel = ref_file.relative_to(ROOT)
            if res.returncode != 0:
                failed.append(name)
                print(f"FAIL  {name}: exit code {res.returncode} ({dt:.0f} s)")
                tail = (res.stdout + res.stderr).strip().splitlines()[-15:]
                print("      " + "\n      ".join(tail))
                continue
            if a.update:
                ref_file.write_text(got)
                print(f"wrote {rel} ({dt:.0f} s)")
                continue
            if not ref_file.exists():
                failed.append(name)
                print(f"FAIL  {name}: no reference {rel} (run with --update)")
                continue
            ref = ref_file.read_text()
            if same(got, ref, TOLERANCE.get(name)):
                print(f"ok    {name} ({dt:.0f} s)", flush=True)
            else:
                failed.append(name)
                print(f"FAIL  {name}: output differs from {rel} ({dt:.0f} s)")
                diff = difflib.unified_diff(
                    ref.splitlines(), got.splitlines(), "expected", "now", lineterm="", n=0
                )
                print("      " + "\n      ".join(diff))
    if failed:
        print(f"\n{len(failed)} of {len(names)} checks failed: {', '.join(failed)}")
        sys.exit(1)
    if not a.update:
        print(f"\nall {len(names)} checks passed")


if __name__ == "__main__":
    main()
