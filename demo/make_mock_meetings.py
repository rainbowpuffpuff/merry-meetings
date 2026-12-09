#!/usr/bin/env python3
"""Mock past meetings for the demo profiles: invented 1:1s, group meetings, a journal club, a collaboration call and a
seminar about ion force fields, membranes and NMR validation. No real meeting content, people or names.

Writes one folder per meeting (meeting.json + transcript.srt, readable by the Meetings app) into OUT, then builds the
similarity index the live agent searches (the Meetings app's meetings_index.py) into INDEX:

    make_mock_meetings.py OUT INDEX
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

MEETINGS = [
    ("2026-10-14-1000", "1:1 with supervisor: scaled charges for calcium at POPC", [
        "Supervisor: So the question for this month is whether the scaled-charge calcium model still holds up next to the newer lipid force fields.",
        "Me: I reran the POPC bilayer with 150 millimolar calcium chloride, 500 nanoseconds, with charges scaled by 0.75.",
        "Me: Calcium binding to the membrane dropped compared to the full-charge model, which is what we expected.",
        "Supervisor: Good. What does the headgroup order parameter response look like, the change in S_CH for the alpha and beta carbons?",
        "Me: The beta carbon goes down roughly in line with the NMR trend, but the alpha carbon barely moves.",
        "Supervisor: That's the electrometer picture: the headgroup tilts when cations bind, and the alpha and beta segments respond differently.",
        "Me: I'm not sure the box is converged; the calcium density near the phosphates is still drifting after 300 nanoseconds.",
        "Supervisor: Then run it longer, at least a microsecond, and check block averages before we compare anything.",
        "Supervisor: And compare with the binding from the NMR titration, not just the order parameters.",
        "Me: Should I also try the Lennard-Jones sigma for calcium from the newer parameter set?",
        "Supervisor: Not yet, one change at a time. First converge, then the sigma.",
        "Me: Okay, so action items: extend to one microsecond, block averages, and compare with the titration data.",
    ]),
    ("2026-10-21-1400", "Group meeting: NMR order parameters as a validation target", [
        "Postdoc: Today I want to show how we use C-H order parameters from NMR to rank lipid force fields.",
        "Postdoc: The order parameter S_CH comes from the dipolar coupling, so we get the magnitude, and the sign from separate experiments.",
        "Postdoc: Most force fields get the acyl chains roughly right, but the glycerol backbone and the headgroup are where they disagree.",
        "Me: How big is the experimental uncertainty, roughly plus or minus 0.02?",
        "Postdoc: About that, so differences under 0.02 we do not interpret.",
        "Supervisor: The point is that the headgroup response to bound ions is a sensitive probe, it's basically an electrometer.",
        "Postdoc: Sampling matters too: headgroup order parameters need at least a few hundred nanoseconds to converge.",
        "Me: Do we weight the backbone carbons the same as the chain carbons when we score a force field?",
        "Postdoc: In the quality metric, yes, every carbon equally, which arguably overweights the chains.",
        "Supervisor: That's something to revisit for the Bayesian fitting, the weighting is a prior choice in disguise.",
        "Postdoc: Next time I'll show the comparison for POPS and other charged membranes.",
    ]),
    ("2026-10-28-1100", "Thesis planning: chapters and timeline", [
        "Supervisor: Let's sketch the thesis. Three chapters plus an introduction is realistic.",
        "Me: Chapter one: scaled-charge ion models at membranes. Chapter two: Bayesian fitting of ion parameters. Chapter three: validation against NMR and scattering.",
        "Supervisor: Chapter two is the methodological core, so it needs a clean benchmark: densities, osmotic coefficients and the order parameter response.",
        "Me: Timeline: chapter one draft by February, the fitting paper by summer.",
        "Supervisor: Be careful with the fitting chapter, reviewers will ask how sensitive the posterior is to the prior.",
        "Me: I planned a prior sensitivity analysis: broad versus informed priors on sigma and epsilon.",
        "Supervisor: And report the effective sample size of the MCMC, not just the posterior means.",
        "Me: Should the introduction cover the older Hofmeister work?",
        "Supervisor: Yes, the surface propensity of halides at the air-water interface, it frames the whole story.",
        "Me: Action items: outline by next week, a reading list, and a figure plan for chapter one.",
    ]),
    ("2026-11-04-1500", "Journal club: machine-learned potentials for electrolytes", [
        "Presenter: The paper trains a neural network potential on DFT data for sodium chloride solutions up to 4 molal.",
        "Presenter: They report osmotic coefficients within experimental error up to about 2 molal, and deviations at higher concentration.",
        "Me: Which functional? With a plain GGA functional the water structure is overstructured.",
        "Presenter: A dispersion-corrected hybrid, revPBE0 with D3, the usual compromise.",
        "Supervisor: The interesting question is transferability: does it get the interface right if trained on bulk only?",
        "Presenter: They don't test interfaces at all, only bulk properties.",
        "Postdoc: Cost is the other issue, it's about a hundred times slower than a classical force field.",
        "Me: Could the ML potential serve as reference data for fitting our classical parameters instead?",
        "Supervisor: Good idea, as long as we know its own error bars.",
        "Presenter: Takeaway: good bulk accuracy, unknown interfacial behaviour, expensive.",
    ]),
    ("2026-11-11-1300", "Collaboration call: calcium binding to POPS membranes", [
        "Collaborator: We have new ITC data for calcium binding to vesicles with 20 percent POPS in POPC.",
        "Collaborator: Binding is clearly stronger than for pure POPC, and the enthalpy is endothermic.",
        "Me: In the simulations calcium bridges two serine headgroups, sometimes a serine and a phosphate.",
        "Collaborator: Can you get a binding constant from the simulations to compare?",
        "Supervisor: Only with care: the box has a fixed amount of salt, so we need the bulk concentration after binding.",
        "Me: I can take the bulk calcium concentration from the density profile far from the membrane.",
        "Collaborator: We also have deuterium NMR on the POPC headgroup in the mixture.",
        "Supervisor: Then compare the order parameter change against bound calcium per lipid, that removes the concentration issue.",
        "Collaborator: I'll send the raw NMR spectra and the ITC fits by the end of the month.",
        "Me: I'll set up the POPC/POPS system with scaled-charge calcium and run three salt concentrations.",
    ]),
    ("2026-11-18-1030", "Methods meeting: iodide at the air-water interface", [
        "Me: I computed the potential of mean force for iodide approaching the air-water interface with umbrella sampling.",
        "Me: Fifty windows, 20 nanoseconds each, WHAM for the reconstruction.",
        "Postdoc: Did you check the overlap between windows? With iodide the interface region often has gaps.",
        "Me: Overlap is fine except two windows near the Gibbs dividing surface; I added extra windows there.",
        "Supervisor: What's the depth of the minimum?",
        "Me: About minus 1.5 kJ per mole with the scaled-charge model, close to zero with full charges.",
        "Supervisor: That's consistent with the surface propensity of large soft anions, the Hofmeister ordering.",
        "Postdoc: Report the error by bootstrapping over windows, not just the statistical error from WHAM.",
        "Me: And the slab is 6 nanometres thick, is that enough?",
        "Supervisor: Check that the density in the middle is flat; if it is, fine.",
    ]),
    ("2026-11-25-1600", "Seminar Q&A: specific ion effects at interfaces", [
        "Speaker: Specific ion effects show up as the Hofmeister series: the same charge, very different behaviour at interfaces.",
        "Speaker: Large polarizable anions like iodide and thiocyanate go to the air-water interface; small hard ions like fluoride stay in the bulk.",
        "Me: How much of that is polarizability versus cavitation and hydration?",
        "Speaker: In our analysis cavitation is the main driving force; polarizability matters but isn't the whole story.",
        "Supervisor: The electronic continuum correction captures part of it with scaled charges, without explicit polarization.",
        "Speaker: Yes, ECC gives the mean-field electronic screening, which is often enough for structure.",
        "Postdoc: What about surface tension? Most models get the trend but not the magnitude.",
        "Speaker: The magnitude depends strongly on the water model, so we compare increments, not absolute values.",
        "Me: Which surface-specific experiment do you trust most?",
        "Speaker: Second harmonic generation and photoelectron spectroscopy on liquid jets are the most direct.",
    ]),
    ("2026-12-02-0930", "1:1: Bayesian fitting of ion parameters", [
        "Me: I've set up the Bayesian fit of sigma and epsilon for calcium, with densities and osmotic coefficients as data.",
        "Me: The surrogate is a Gaussian process trained on 60 simulations across the parameter space.",
        "Supervisor: How do you handle the simulation noise in the likelihood?",
        "Me: I add the statistical error of each simulated property to the experimental error in quadrature.",
        "Supervisor: Good. And the model error? The force field can't reproduce everything at once.",
        "Me: Not yet. I was thinking of a discrepancy term, one extra variance per property.",
        "Supervisor: Reasonable, but report how the posterior moves when you include it.",
        "Me: The posterior for sigma is tight, epsilon is almost flat, the data don't constrain it.",
        "Supervisor: Typical. Add the order parameter response as a target, it's sensitive to binding and should constrain epsilon.",
        "Me: Action items: add the discrepancy term, include the order parameter target, and run a prior sensitivity check.",
    ]),
]


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write(out: Path) -> None:
    for mid, title, lines in MEETINGS:
        folder = out / mid
        folder.mkdir(parents=True, exist_ok=True)
        start = f"{mid[:10]}T{mid[11:13]}:{mid[13:15]}"
        (folder / "meeting.json").write_text(json.dumps({"title": title, "start": start, "source": "mock"}, indent=1))
        t, blocks = 4.0, []
        for i, line in enumerate(lines, 1):
            dur = max(4.0, len(line.split()) * 0.42)
            blocks.append(f"{i}\n{srt_time(t)} --> {srt_time(t + dur)}\n{line}\n")
            t += dur + 9.0   # gaps: the rest of the conversation
        (folder / "transcript.srt").write_text("\n".join(blocks))


def build_index(out: Path, index: Path) -> None:
    app = Path(__file__).resolve().parents[2] / "meetings-app" / "meetings_index.py"
    py = Path.home() / ".local" / "share" / "meetings" / "venv" / "bin" / "python"
    env = dict(os.environ, MEETINGS_DIR=str(out), MEETINGS_INDEX_DIR=str(index), MEETINGS_THREADS="2")
    index.mkdir(parents=True, exist_ok=True)
    subprocess.run(["nice", "-n", "10", str(py), str(app), "build"], env=env, check=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    out, index = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    write(out)
    build_index(out, index)
    print(f"{len(MEETINGS)} mock meetings in {out}; index in {index}")
