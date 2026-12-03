import os
import sys
import time
import traceback


def _repo_root(start):
    """The repository root: the first parent of `start` that holds src/hyperphase/. Copies of this script (e.g. the run files in paper_runs/ and its done/ folder) then run from any depth."""
    d = os.path.abspath(start)
    while not os.path.isdir(os.path.join(d, "src", "hyperphase")):
        parent = os.path.dirname(d)
        if parent == d: raise FileNotFoundError(f"no src/hyperphase/ folder above {start}")
        d = parent
    return d

REPO_ROOT = _repo_root(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))   # the package, also without `pip install -e .`
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):   # mute "looking for spidermanrc..." in every process
    import fspiderman as sp
from hyperphase.bands import detector_label, filter_lambda, filter_loc, JOINT_INSTRUMENTS, joint_name, resolve_instrument
from hyperphase.defaults import (A_B_BOUNDS, DEFAULT_A, DEFAULT_A_B, DEFAULT_N_BINS, DEFAULT_N_ORBITS, DEFAULT_U, DEFAULT_U_BOL, F_BOUNDS,
                                 OFFSET_BOUNDS)
from hyperphase.noise import NoNoiseLevelError, rms_1min
from hyperphase.targets import hi_planets_by_name
from hyperphase.model import ConstantBandAlbedo, FittingConfig, ScaledBandAlbedo   # ScaledBandAlbedo(1.): A = A_B, the A_B-coupled alternative (only within the physical prior A_B_BOUNDS, where A >= 0)
from hyperphase.retrieval.likelihood import make_logl
from hyperphase.retrieval.priors import Parameter, ParameterSet, Uniform
from hyperphase.retrieval.sampler import bayes_factor, posterior_summary, run_nested_fit, SamplerConfig
from hyperphase.retrieval.simulate import simulate_data
from hyperphase.retrieval.storage import dataset_tag, load_fit, run_subfolder, setup_differences


####################################################################################################
### Input
####################################################################################################

# Planet data
planet = hi_planets_by_name("TOI-2431 b") # "TOI-2431 b", "K2-141 b", "TOI-2260 b", "K2-157 b", KOI-1843.03

u, u_bol = DEFAULT_U, DEFAULT_U_BOL   # transit and irradiance limb darkening (baseline settings, src/hyperphase/defaults.py)

A_B_true = DEFAULT_A_B   # injected Bond albedo (baseline settings, src/hyperphase/defaults.py)

A_model = ConstantBandAlbedo(DEFAULT_A)   # band-integrated albedo A of the reflected light, independent of A_B

# Filters to be used: one dataset and one set of fits PER ENTRY, exactly as if the script were run once per entry (every other input is shared). An
# entry is a band name, or a JOINT fit of several detectors - one shared (A_B, F), one baseline per detector, as in the bias analysis
# (JWST_RETRIEVALS) - spelled either as the tuple of band names, ("JWST_NIRSpec.G395H_NRS1", "JWST_NIRSpec.G395H_NRS2"), or as its alias in
# bands.JOINT_INSTRUMENTS, "JWST_NIRSpec.G395H_joint". The joint dataset draws its detectors from ONE noise stream, so its first detector's
# data are exactly the single-detector dataset of the same seed. "MIRI/F1280W" etc. have no PandExo mode: rms_1min takes sigma_1min from
# inputs/noise/custom_sigma_1min.csv. A band with no noise level for this planet (MIRI imaging for every planet but TOI-2431 b) is skipped with a
# warning, and the other entries still run.
instruments = ("JWST_NIRSpec.G395H_NRS1",)   # e.g. ("JWST_NIRSpec.G395H_NRS1", "JWST_NIRSpec.G395H_NRS2", "JWST_NIRSpec.G395H_joint", "MIRI/LRS", "MIRI/F1280W")

INSOL_TRUTH = "hyperillum"   # insolation model the simulated data are drawn from (no redistribution in the truth: any fitted F is bias)
F_TRUE = None                # heat redistribution of the truth, only for a redistribution truth (irradiance.REDIST_MODELS; None otherwise); the fitted F is then compared with it
MODELS = ("hyperillum", "naive", "naive_redist")  # insolation models fitted to those data; each one is sampled with its OWN pset (see PSETS)
# A fourth model can be added or run alone: "hyperillum_redist", the extended source with the redistribution F (its fit joins the dataset of the others: same tag).
# Fitted to a planet without redistribution, a model with F returns an A_B posterior below that of its bare-rock counterpart, also with the correct irradiance:
# F cannot be negative and is anticorrelated with A_B (an effect of the boundary F = 0, not of the model).

seed = 42

n_bins = DEFAULT_N_BINS # number of bins in one orbit
n_orbits = DEFAULT_N_ORBITS # number of orbits observed

sigma_1min_scaling = 1. # scale the noise level

# Priors (uniform, the shared ranges of src/hyperphase/defaults.py); ParameterSet fixes the column order of theta and of res.samples. One baseline per detector:
# "offset" for a single band, "offset_<label>" per detector of a joint fit (labels: bands.detector_label, e.g. NRS1, NRS2).
_A_B = Parameter("A_B", Uniform(*A_B_BOUNDS), r"$A_B$")
_F   = Parameter("F",   Uniform(*F_BOUNDS), r"$F$")

def offset_param(label=None):
    return Parameter("offset" if label is None else f"offset_{label}", Uniform(*OFFSET_BOUNDS), "offset [ppm]" if label is None else f"offset {label} [ppm]")

def psets_for(labels=None):
    """{model: ParameterSet} for a single band (labels=None) or the detectors `labels` of a joint fit; each model is sampled with its OWN set (only the two models with
    redistribution have F)."""
    offsets = (offset_param(),) if labels is None else tuple(offset_param(l) for l in labels)
    return {"hyperillum":        ParameterSet((_A_B, *offsets)),
            "naive":             ParameterSet((_A_B, *offsets)),
            "naive_redist":      ParameterSet((_A_B, *offsets, _F)),
            "hyperillum_redist": ParameterSet((_A_B, *offsets, _F))}

# Sampler. pfrac=0.8 -> effort on the posterior; pfrac=0 -> all effort on lnZ (for the Bayes factor)
sampler = dict(dynamic=True, pfrac=0.8, nlive=500, nlive_batch=250, maxbatch=10, dlogz=0.01, nprocs=12)


####################################################################################################
####################################################################################################
####################################################################################################


OUTDIR = os.path.join(REPO_ROOT, "retrievals", "dynesty_results")   # every run saves here, also those of paper_runs/ (make_runs.py); null tests, free geometry etc. in subfolders (run_subfolder)


def run_instrument(instrument):
    """The whole pipeline for ONE entry of `instruments` - a band, or a joint fit of several detectors - with every other input taken from the module-level settings above: noise
    level(s), simulated data, the fit of every model in MODELS, summary and Bayes factors. Returns {model: NestedFit}. Running the script with several entries is identical to
    running it once per entry. Raises NoNoiseLevelError when a band has no noise level for the planet (the caller skips the entry)."""
    dets = resolve_instrument(instrument)
    joint = isinstance(dets, tuple)
    bands = list(dets) if joint else [dets]
    labels = [detector_label(b) for b in bands] if joint else None
    name = joint_name(bands) if joint else dets   # the instrument part of the file names

    # Noise level per band, straight from PandExo (served from the cache), or CUSTOM_SIGMA_1MIN where PandExo has no mode
    sigmas = [sigma_1min_scaling * rms_1min(planet, b, filter_lambda(b, planet)) for b in bands]   # filter_lambda(b, planet): the planet's own part of the band where its host saturates the rest (PARTIAL_BANDS)

    # context for simulating data functions: one FittingConfig per band; a tuple of them is a detector set (fitted jointly)
    cfgs = [FittingConfig(planet=planet, filter_path=filter_loc(b), l1=filter_lambda(b, planet)[0], l2=filter_lambda(b, planet)[1], A_=A_model,
                          sigma_1min=s_, n_orbits=n_orbits, n_bins=n_bins, reflected=True, u_bol=u_bol, u=u) for b, s_ in zip(bands, sigmas)]
    cfg = tuple(cfgs) if joint else cfgs[0]

    print(f"\n{planet.name}   a/Rs = {planet.R/planet.r2:.3f}, Rp/Rs = {planet.r1/planet.r2:.4f}, T_eff = {planet.T2_eff:.0f} K" + ("   JOINT fit of " + " + ".join(labels) if joint else ""))
    for b, c in zip(bands, cfgs):
        print(f"   [{b}, {c.l1*1e6:.2f}-{c.l2*1e6:.2f} um]   noise level (1 min) = {c.sigma_1min:.1f} ppm   ->   1-sigma per bin (over all orbits) = {c.sigma_bin:.1f} ppm")
    print(f"period = {planet.period*24*60:.1f} min -> {n_bins} bins of {planet.period*24*60/n_bins:.1f} min")

    # SIMULATED OBSERVATION. Reproducible: the same inputs and seed give the same data (the same seed in every band draws the same standardised noise,
    # scaled by each band's sigma_bin; a joint dataset continues one stream across its detectors, so its first detector's data equal that band's
    # single dataset).
    data = simulate_data(cfg, A_B_true, insolation_model=INSOL_TRUTH, seed=seed, plotting=False, labels=labels, **({} if F_TRUE is None else dict(F=F_TRUE)))

    # LogLikelihoods. Same data for every model, each with its own pset (a JointGaussianLogL for a detector set)
    PSETS = psets_for(labels)
    missing = [m for m in MODELS if m not in PSETS]
    if missing: raise ValueError(f"no pset for model(s) {missing}; PSETS has {tuple(PSETS)}")
    logls = {m: make_logl(cfg, data, m, PSETS[m], labels=labels) for m in MODELS}

    # Dynesty. `tag` is everything the models share - it is the DATASET (retrieval.storage.DATASET_TAG), which 01_retrieval_example.ipynb finds again with
    # find_dataset. The free parameters differ per model, so "priors-..." goes LAST, after {insolation_model} (which run_nested_fit fills in): one
    # glob on tag then picks up every model of this dataset whatever it was sampled with, while runs with different free parameters still cannot
    # overwrite each other.
    tag = dataset_tag(planet, instrument, sigmas, A_label=A_model.label, A_B=A_B_true, n_bins=n_bins, n_orbits=n_orbits, sigma_scaling=sigma_1min_scaling, seed=seed, pfrac=sampler["pfrac"])

    # What the tag does not record decides the subfolder: the truth (null test, redistribution) and a sampled geometry
    outdir = os.path.join(OUTDIR, run_subfolder(data["truth"], {n for m in MODELS for n in PSETS[m].names}))

    def outfile_of(pset):
        return os.path.join(outdir, tag + "_{insolation_model}" + f"_priors-{'+'.join(pset.names)}.pkl")   # {insolation_model} stays a placeholder for run_nested_fit

    # A stored fit of this tag is replaced only by a repeat of the same setup (truth, limb darkening, stellar model, ...), never by another experiment
    for m in MODELS:
        path = outfile_of(PSETS[m]).format(insolation_model=m)
        diffs = setup_differences(load_fit(path), data, cfg) if os.path.exists(path) else []
        if diffs: raise FileExistsError(f"{os.path.relpath(path)} holds a run with another setup ({'; '.join(diffs)}): delete it, or set OUTDIR to another folder")

    t0 = time.perf_counter()
    fits = {}
    print(f"\ndataset tag: {tag}")
    for m, L in logls.items():
        print(f"\n=== {m} " + "=" * 70)
        scfg = SamplerConfig(seed=seed, outfile=outfile_of(PSETS[m]), **sampler)
        fits[m] = run_nested_fit(L, PSETS[m], scfg)

    # Summary. The injected value of every parameter any model samples (every baseline is 0): without redistribution in the truth the injected F is 0,
    # so the posterior's distance from it IS the bias (posterior_summary only quotes a bias for parameters a model actually samples, so one base
    # serves every model).
    base = dict(A_B=A_B_true, F=0. if data["truth"]["F"] is None else data["truth"]["F"], **{p_.name: 0. for p_ in PSETS["hyperillum"].params if p_.name.startswith("offset")})
    print("\n" + "=" * 78)
    for f in fits.values():
        posterior_summary(f, base)

    # Bayes factors of hyperillum (the truth's model for INSOL_TRUTH = "hyperillum"): "can these data tell hyperillumination from the naive alternative,
    # and from the naive alternative that is allowed to hide the difference in a redistribution F?" The last pair lets both irradiation models redistribute heat: the prior of F is
    # the same in both, so it cancels (against "hyperillum" the F prior of "naive_redist" adds an Occam term).
    for num, den in (("hyperillum", "naive"), ("hyperillum", "naive_redist"), ("hyperillum_redist", "naive_redist")):
        if num in fits and den in fits:
            bayes_factor(fits, num, den, K=200)

    print(f"\n{name}: {(time.perf_counter() - t0)/60:.1f} min")
    for m, f in fits.items():
        print(f"   {m:17s} -> {f.meta.get('file', '(not saved)')}")
    return fits


# Everything below spawns the dynesty pool. multiprocessing uses SPAWN here, so each worker re-imports this file - without the guard it would re-run
# the whole script (PandExo, the fit, ...) in every worker.
if __name__ == "__main__":
    t_all = time.perf_counter()
    results, skipped, failed = {}, {}, {}
    for k, instrument in enumerate(instruments, 1):
        print("\n" + "#" * 100 + f"\n### {instrument if isinstance(instrument, str) else joint_name(instrument)}   ({k} / {len(instruments)})\n" + "#" * 100)
        try:
            results[instrument] = run_instrument(instrument)
        except NoNoiseLevelError as e:   # no noise level for this planet in this band (no PandExo mode or CUSTOM_SIGMA_1MIN entry, unobservable, or fully saturated): skipped, the others still run
            skipped[instrument] = str(e)
            print(f"\nWARNING: {instrument} skipped for {planet.name} - no noise level: {e}", file=sys.stderr, flush=True)
        except Exception as e:   # any other failure of one band must not cost the other bands their run - as separate runs would not
            failed[instrument] = f"{type(e).__name__}: {e}"
            traceback.print_exc()

    print("\n" + "=" * 100 + f"\ntotal {(time.perf_counter() - t_all)/60:.1f} min: {len(results)} of {len(instruments)} instrument(s) run" + (f", {len(skipped)} skipped" if skipped else "") + (f", {len(failed)} FAILED" if failed else ""))
    nm = lambda ins: ins if isinstance(ins, str) else joint_name(ins)
    for instrument, fits in results.items():
        print(f"   {nm(instrument):26s} " + ", ".join(f"{m} lnZ = {f.meta['lnZ']:.3f}" for m, f in fits.items()))
    for instrument, reason in skipped.items():
        print(f"   {nm(instrument):26s} SKIPPED: {reason}")
    for instrument, err in failed.items():
        print(f"   {nm(instrument):26s} FAILED: {err}")
    if failed: sys.exit(1)
