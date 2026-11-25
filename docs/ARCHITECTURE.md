# NSM architecture

**Phase 1 deliverable of `.claude/plans/NSM_CODE_HEALTH_REFACTOR.md`.**
**Verified:** 2026-08-15, against `main` at commit `73a0326`. The `NSM.datasets`
subgraph and its §3 rows re-verified 2026-08-22 after the §8.0 slice-A split of
`sdf_dataset.py` into `datasets/utils.py` + `datasets/mesh_sampling.py`.

> ⚠️ The structural claims below — layering, the single cycle, the star-import surface, the
> six traps — have not been re-checked since the Aug 2026 seeding work, which changed
> `sdf_dataset.py` by 104 lines. Re-run the `ast` pass before relying on any of them.
>
> The same applies to every `file:line` on this page, including §7's defect-class table:
> the counts and the classes hold, but a line number may no longer land on the code it
> names. Re-locate by symbol.

Method: import edges extracted with Python's `ast` over all 55 `.py` files, recording each
import's enclosing scope so deferred imports are distinguished structurally. Coverage from
`pytest testing/ --cov=NSM`. Caller counts exclude `build/lib/`, which is a stale
gitignored copy of the whole package and double-counts every naive `grep -r`.

Findings referenced here were catalogued in a staging register
(`docs/AUDIT_FINDINGS.md`) that was retired on 2026-08-22 once everything in it had a
durable home: issues #40–#61 on the tracker, the `SCOPE.md` §2.8 rulings, and the
Phase-2 prose corrections. The register itself survives in git history; status rulings
are in [`SCOPE.md`](SCOPE.md).

---

## 1. Baseline

Per `CLAUDE.md` § Four rules, the size and coverage numbers that used to be tabulated here
are not committed — they were stale within two days of being written. Regenerate them:

```bash
pytest testing/ --cov=NSM --cov-report=term-missing   # coverage, test count, runtime
tokei NSM/ || cloc NSM/                               # lines
```

Two things about those numbers do **not** regenerate, and are the reason this section
exists at all:

- **Docstring coverage is the wrong metric.** 31 of the documented public symbols have
  docstrings that *contradict* the code. No coverage number detects that; it is what
  Phase 2 is for.
- **Coverage understated the gap.** `train/deprecated/` (880 lines) had no `__init__.py`,
  was never imported, and so did not appear in the denominator at all. Deleted Sep 2026
  (`SCOPE.md` §2.2), which is the only way that gap closes: an untested module absent from
  its own coverage denominator reads as covered.

---

## 2. Dependency graph

```mermaid
flowchart LR

  subgraph ROOT["NSM (top level)"]
    NSMpkg["__init__"]
    Uutils["utils"]
    Ulrmig["_lr_migration"]
    Ulosses["losses"]
  end

  subgraph CFG["NSM.configs (no __init__.py)"]
    Cgen["generate_sdf_default_config"]
  end

  subgraph DS["NSM.datasets"]
    DSpkg["__init__"]
    DSsdf["sdf_dataset"]
    DSms["mesh_sampling"]
    DSutils["utils"]
  end

  subgraph ME["NSM.mesh"]
    MEpkg["__init__"]
    MEmain["main"]
    MEcorr["correspondence_metrics"]
    MEinterp["interpolate"]
    MErefine["refine_mesh"]
    MEtri["triangle_metrics"]
  end

  subgraph MD["NSM.models"]
    MDpkg["__init__"]
    MDdeep["deep_sdf"]
    MDload["loader"]
    MDmpa["modulated_periodic_activations"]
    MDtri["triplanar"]
  end

  subgraph RC["NSM.reconstruct"]
    RCpkg["__init__"]
    RCmain["main"]
    RClat["latent_fit"]
    RCwb["wandb_logging"]
    RCcart["cartilage_func"]
    RCs3["reconstruct_latent_S3"]
    RCpred["predictive_validation_class"]
    RCeval["recon_evaluation"]
    RCutils["utils"]
  end

  subgraph TR["NSM.train"]
    TRpkg["__init__"]
    TRtds["train_deep_sdf"]
    TRutils["utils"]
  end

  NSMpkg --> Uutils
  Ulrmig --> Uutils
  Uutils -.->|"deferred import"| Ulrmig

  DSpkg -->|star| DSsdf
  DSsdf --> DSms
  DSsdf --> DSutils
  DSms --> DSutils

  MEpkg -->|star| MEmain
  MEcorr --> MEtri
  MErefine --> MEtri
  MEinterp --> Uutils

  MDpkg -->|star| MDdeep
  MDpkg --> MDmpa
  MDpkg --> MDtri
  MDpkg --> MDload
  MDload --> MDdeep
  MDload --> MDtri
  MDload --> MDmpa
  MDtri --> MDdeep

  RCpkg -->|star| RCmain
  RCpkg --> RCs3
  RCpkg --> RCcart
  RCmain --> RClat
  RCmain --> RCwb
  RCmain --> RCutils
  RCmain --> RCeval
  RCmain --> RCpred
  RCmain --> DSpkg
  RCmain --> DSsdf
  RCmain --> MEpkg
  RCmain --> Ulosses
  RClat --> RCutils
  RClat --> Ulosses
  RCeval --> RCutils
  RCeval --> RCpred
  RCeval -.->|"deferred import"| RCmain
  RCs3 --> DSpkg
  RCs3 --> RCutils

  TRpkg --> TRtds
  TRpkg --> TRutils
  TRtds --> Uutils
  TRtds --> Ulosses
  TRtds --> RCpkg
  TRtds --> TRutils
  TRdep1 --> Uutils
  TRdep1 --> RCpkg
  TRdep1 --> TRutils
  TRdep2 --> Uutils
  TRdep2 --> RCpkg
  TRdep2 --> TRutils

  classDef dead stroke-dasharray: 5 5
  class MErefine,TRdep1,TRdep2 dead
```

**Layering is clean and strictly unidirectional:**
`train` → `reconstruct` → {`datasets`, `mesh`, `losses`} → `utils`.
Nothing lower imports anything higher. This is better than the plan assumed, and it means
Phase 4's decompositions are local — no layer inversion has to be untangled first.

**`NSM.models` is fully isolated** — zero edges to or from any other subpackage. That is
why `from NSM.models import TriplanarDecoder` is cheap for the consumer, and it is a
property to preserve deliberately rather than by luck (see `SCOPE.md` §3.3).

**Exactly one cycle,** `utils` ↔ `_lr_migration`, and it is deliberate: deferred at one end
(`utils.resolve_schedule_targets`, inside the `if None in targets:` branch), documented at
both, and
structured so the shim deletes in one line. **Not a refactor target.**

**Hub:** `NSM.utils` has by far the highest in-degree — 8 importers. It is the module that
held the LR bug and it is still the module every change radiates from.

### 2.1 The mesh cluster

`{refine_mesh, correspondence_metrics, triangle_metrics, interpolate}` is 2,104 lines,
16% of the library. Until v0.4.0, `NSM/mesh/__init__.py` imported only `main`, so these
four were reachable only by importing each submodule by name. They are now imported in
`NSM/mesh/__init__.py` and listed in `__all__`. They are not dead code (`SCOPE.md` §2.3).

---

## 3. Module ledger

Only the columns that do **not** regenerate. Line counts, coverage and importer counts are
a command away (§1); `bad` is the count of docstrings that *contradict* the implementation,
which is audit judgement and exists nowhere else. Status rulings and their reasoning are in
[`SCOPE.md`](SCOPE.md) §2 — this is the index, that is the argument.

Modules with no inaccurate docstrings and an unremarkable status are omitted.

| Module | bad | Status |
|---|---|---|
| `datasets/sdf_dataset.py` | 7 | prod — classes only since the §8.0 slice-A move (2026-08-22); since §8.0.F (2026-08-24) the cache shell (`get_sample_data_dict`) runs once in `SDFSamples`, with the class-specific half in the private `_build_subject` hook, and the cache key is the named `hash_params` mapping; since Nov 2026 the cache files and the batch draw are `datasets/sliced_cache.py` (§9) |
| `mesh/refine_mesh.py` | 6 | research — runs since §8.0.I (2026-08-26), which executed SCOPE §2.3's three conditions: the `UnboundLocalError` on its own defaults, the cross-mesh precondition warning, the module docstring |
| `reconstruct/main.py` | 5 | prod — `reconstruct_mesh` only since §8.0.E (2026-08-24: `get_mean_errors` moved, the dead pair deleted); re-import surface for all three split-off modules. §8.0.J (2026-08-27) split its body into `_build_reference_mesh` / `_sample_subject` / `_assemble_result`, all keyword-only; the 58-parameter public signature is untouched and belongs to §8.0.O with `mesh/main.py`'s two |
| `reconstruct/latent_fit.py` | 0 | prod — the latent-optimization stack, received from `main.py` (§8.0.C). §8.0.K (2026-08-27) split `reconstruct_latent`'s 191-line nested loss into `_select_samples` / `_recon_loss` / `_regularization_losses`, all keyword-only, and added `n_samples_per_chunk` (#75); the 38-parameter public signature is untouched and belongs to §8.0.O with `reconstruct_mesh`'s and `mesh/main.py`'s two |
| `reconstruct/wandb_logging.py` | 0 | prod — wandb result preparation, same move |
| `reconstruct/recon_evaluation.py` | 0 | prod — per-subject losses + `get_mean_errors`, received from `main.py` (§8.0.E, 2026-08-24) |
| `mesh/main.py` | 5 | prod |
| `train/utils.py` | 3 | prod |
| `utils.py` | 2 | prod |
| `models/triplanar.py` | 2 | prod |
| `models/loader.py` | 2 | prod |
| `models/deep_sdf.py` | 2 | prod |
| `mesh/interpolate.py` | 2 | prod |
| `losses.py` | 2 | research — gated behind `NotImplementedError` |
| `reconstruct/reconstruct_latent_S3.py` | 2 | deferred research |
| `datasets/utils.py` | 0 | prod — leaf helpers, received from `sdf_dataset.py` (§8.0, 2026-08-22) |
| `datasets/mesh_sampling.py` | 0 | prod — the two reader pipelines, same move |
| `_lr_migration.py` | 0 | prod (transitional — delete-when in its header) |

**Coverage is inverted relative to risk**, and worse than the plan assumed: the four
modules on the production path (`sdf_dataset`, `reconstruct/main`, `mesh/main`,
`train_deep_sdf`) are the least covered, while the two research modules nothing imports are
the best covered. That ordering is the durable finding; the percentages are not.

---

## 4. Import-time side effects

Ten modules do something at import beyond defining names. Two matter:

**`reconstruct/main.py` — `logging.basicConfig(...)` at module scope: fixed 2026-08-26
(§8.0.G), do not reintroduce.** It reconfigured the **root logger of the host process**,
and because `reconstruct/__init__.py` star-imports `.main` it fired on any
`import NSM.reconstruct` — invisible at the call site — hitting the downstream consumer
on every NSM fit. `NSM/__init__.py` now installs a `NullHandler` on the `"NSM"` logger
instead: a library configures its own hierarchy and nothing else. Pinned by
`testing/NSM/test_observability.py`, which records the root logger's handlers and level
across the import in a subprocess.

**`NSM/utils.py` — warns at import when `schedulefree` is absent.** Because
`NSM/__init__.py` does `from . import utils`, this fires on *any* `import NSM.*`
whatsoever. It is now a `UserWarning` on **stderr**, not the stdout `print` this entry
described (re-measured 2026-08-26: `python -c 'import NSM'` emits
`UserWarning: schedulefree not found, skipping import`). Why that mattered, and still
does for every *other* import-time print: `kneepipeline/steps/run_nsm.py:340-342` runs
each NSM fit in a subprocess and parses **the last line of its stdout as JSON**, so
NSM's stdout is a contract surface. §8.0.G settled that generally: every
diagnostic in `NSM/` goes through `logging`, and `test_observability.py` fails if a
`print` reappears anywhere but the `configs/generate_sdf_default_config.py` generator
script. It used to carve out `train/deprecated/`; that directory is gone (`SCOPE.md`
§2.2), so the sweep now covers every file under `NSM/`.

The rest: three separate `try/except` optional-dependency probes that log and set module
globals (`recon_evaluation.py`, `sdf_dataset.py`, `correspondence_metrics.py` —
the last silently switches exact point-to-surface distance to a nearest-vertex fallback);
`loss_l1 = torch.nn.L1Loss(...)` instantiated at import in **four** separate training
modules; `today_date` frozen at import time in `sdf_dataset.py`; and top-level `import
wandb` in every trainer.

`configs/generate_sdf_default_config.py` is the fixed reference case — its write is now
`__main__`-guarded, with the prior defect recorded in a comment.

---

## 5. The star-import surface

Four star-imports, all in `__init__` files, and **no `__all__` anywhere in `NSM/`**
(verified: `grep -rn __all__ NSM/` returns nothing). Each therefore re-exports every
non-underscore name in the source module, including its imported third-party modules.

`NSM.reconstruct` is the worst: alongside its real API it publicly exposes `os`, `sys`,
`torch`, `np`, `wandb`, `copy`, `time`, `mskt`, `logging`, `logger`, `fnmatch`,
`create_mesh_adaptive`, `combine_meshes`, `eikonal_loss`, `read_mesh_get_sampled_pts`,
`read_meshes_get_sampled_pts` and `adjust_learning_rate` — 138 de-facto exports across the
package in total.

`NSM.models` inherited a subtler problem: `from .deep_sdf import *` runs *before* the
explicit imports, and `deep_sdf` defined its own `Sine` with a hardcoded `w0=30` while
`modulated_periodic_activations` defines a different `Sine` taking `w0` as an argument, so
`NSM.models.Sine` resolved to the hardcoded one. *Closed in §8.0.H — there is one `Sine`,
and `deep_sdf` imports it.* The star-import that decided which one is still there, and is
still the reason the ordering mattered.

---

## 6. Duplicated logic and name traps

The plan flagged one. There are six.

| Trap | Where | Why it bites |
|---|---|---|
| **Two `adjust_learning_rate`** | `utils.adjust_learning_rate` (target-keyed, per-epoch) and `reconstruct/utils.py` (step decay for latent fitting) | Unrelated signatures, same name, and the second is *leaked into `NSM.reconstruct`'s namespace* by the star-import — so `from NSM.reconstruct import adjust_learning_rate` silently gets the wrong one. |
| ~~**Four `loss_l1 = torch.nn.L1Loss(...)`**~~ | *Closed in §8.0.P.* One remains, in `train_deep_sdf.py`. The two `deprecated/` trainers went with the directory (`SCOPE.md` §2.2) and the fourth with `train_deep_sdf_multi_head` (§2.1). | Kept as an entry because the duplication was a symptom: each copy arrived with a trainer that was forked rather than shared, which is also what put 47% of the multi-head trainer verbatim inside `train_deep_sdf.py`. |
| ~~**Two `Sine` classes**~~ | *Closed in §8.0.H.* The `deep_sdf` copy (w0 hardcoded, `__init__` misspelled as `__init` and so name-mangled to `_Sine__init`, never ran) is deleted; `deep_sdf` imports `modulated_periodic_activations.Sine` and `get_activation("sin")` returns `Sine(w0=30)`. Both computed `sin(30 * x)`, so no run's arithmetic changed. | Kept as an entry because *why* it was hard to see is the durable part: the star-import ordering, not the duplication. |
| **Two edge-ratio implementations** | `correspondence_metrics.triangle_health` and `triangle_metrics.py` | Divergent results from the same-named statistic. |
| ~~**Two mesh-building tails**~~ | *Closed in §8.0.I.* `create_mesh` and `create_mesh_adaptive` each carried the whole reshape → zero-crossing check → extract → rescale → save sequence; `_finish_meshes` is it once. | The durable part is *how* they had already drifted: the adaptive copy forwarded `verbose` to the extraction twins and the dense one did not. Nothing named the two copies, so nothing compared them — duplication behind a caller boundary has no name trap to notice. |
| ~~**Five unvalidated face reshapes**~~ | *Closed by [#57](https://github.com/gattia/nsm/issues/57) in §8.0.I.* `triangle_metrics.get_faces` is the one accessor; `refine_mesh` imports the name it used to define, so `refine_mesh.get_faces` still resolves — to the same object, with no forwarder and no second docstring to drift. | Kept because the *reason* it survived is durable: `reshape(-1, 4)` reads as a validation and is not one. It raises or silently fabricates depending on the cell count mod 4, so testing it on one mesh proves nothing about another. |
| **`train_deep_sdf` defined twice** | `train/train_deep_sdf.py` and `train/train_deep_sdf_multi_head.py` | Same function name in two modules, second parameter is `model` in one and `models` in the other. Tests alias them to disambiguate. |
| ~~**`unpack_pts` / `unpack_numpy_data`**~~ | *Closed by the sliced cache, Nov 2026.* Both are deleted with the `.npz` cache layout they decoded. `datasets/sliced_cache.py` writes and reads the layout (§9). | `datasets/_npz_cache_migration.py` still reads the `.npz` layout, until it is deleted. |
| **Latent gradients scale with the query-point count** | `triplanar.UniqueConsecutive` and `triplanar.FastUnique` | Both custom backward passes amplify the latent gradient by N — measured 10.00× at N=10 and 1000.00× at N=1000, **identically on both paths**. It is a long-standing library convention, not a `FastUnique` regression: inside `reconstruct_latent` the reconstruction term reaches the latent through this ×N path while the L2/norm-penalty terms reach the same leaf directly, so an enabled `latent_reg_weight` is effectively divided by the number of query points (`l2reg_recon` is `false` in both shipped configs, so no shipped run is affected). Patching one class alone desynchronises the two decoder interfaces; changing the convention rescales every training run and needs a § History entry. |

---

## 7. Recurring defect classes

216 findings were recorded. Grouping them by *shape* rather than by module is what makes
them actionable, and it is what `CLAUDE.md`'s "fix the class of defect, not the reported
instance" asks for. The LR bug's class is the largest group.

| Class | Count | Representative |
|---|---|---|
| **Undocumented positional/index ordering** — the LR bug's exact shape | ~12 | `reconstruct_mesh`: reconstructed mesh order *is* the surface identity contract, named nowhere, hardcoded by the consumer. `losses.compute_sdf_gradients`: `cat([latent, points])` with nothing validating the width. *`mesh.create_mesh_adaptive`'s 17 positional args into `create_mesh` are keywords since §8.0.I, and the fourth of them was wrong — [#60](https://github.com/gattia/nsm/issues/60), `KNOWN_ISSUES.md` § History 19.* |
| **Parameter accepted and silently ignored** | ~10 | `get_pts_center_and_scale`: `center=` / `scale=` are rebound before they are read, so both operations happen unconditionally. `n_pts_random` swallowed by `**kwargs` — the consumer passes 100,000 for it. *`models/` is swept ([#20](https://github.com/gattia/nsm/issues/20), §8.0.H): `normalize_coordinates`' `padding`, `Decoder`'s `xyz_in_all` and `latent_noise_sigma`, and `VAEDecoder`'s `activation` are deleted. `reconstruct_mesh`'s `**kwargs` refuses everything but the deprecated key since §8.0.J — measured, five of five misspellings of real parameters ran silently before it; `KNOWN_ISSUES.md` § History 20.* **Deleting the name is only half the fix where the function keeps `**kwargs`** — `Decoder` does, so each deleted argument raises when set truthy rather than going back to being ignored. *§8.0.L found the variant with no `**kwargs` to hide behind: a value read where it is named and acted on somewhere else. `train_epoch`'s `multi_object_overlap` raised 174 lines below the read, its `eikonal_weight` was accepted at the one entry point of three that did not gate it, and its `surface_weighting` length was a bare `assert` in the innermost loop — under `python -O` that one silently rescaled the loss. All three are refused at the top of the function now.* *§8.0.M found the variant where the shadow is a **config key of the same name**: `save_model_params`' `list_mesh_paths` argument was placed and then merged over by `dict_save.update(config)`, and the shipped `default_config.json` carries that key as `null`, so every default run recorded no subject list at all. It is also the case where the class's usual remedy inverts — the parameter is the authoritative source and the config's copy is the stale artifact, so the fix is precedence, not deletion. `KNOWN_ISSUES.md` § History 26.* *§8.0.N′ found the variant where the argument is honoured at one end of the function and hardcoded at the other: `compare_cart_thickness`'s `regions_label` named the array to transfer, and pymskt's readers then opened `get_scalar("labels")` regardless, so no value but the default had ever worked. Deleted in v0.4.0. `orig_cart` is also never read, but it is a slot in a fixed-layout list rather than a parameter, so it stays (`SCOPE.md` §2.5).* *§8.0.N found the variant a **fix** creates: ungating 58 `logger` calls from `if verbose:` left two `verbose` parameters with no reader at all (`SDFSamples.load_mesh_step`, `_process_meshes_for_wandb`), and they were exactly the two `_verbose_deprecation` had exempted from the bridge **because** their `verbose` was required. Both deleted with their last reader. Removing a gate is a move that can manufacture this class, so the sweep has to run after the cleanup, not before.* *§8.0.R swept the whole documented function surface for it and came back **empty** — every candidate was a polymorphic interface whose *sibling* reads the parameter (`epoch` on three decoders, `cache_path` on the two `_upgrade_cached_layout` implementations), which is the discriminator this class needs before #20's delete-the-parameter remedy is safe: judge a hook across every implementation, not per function. The live instances are all one frame up, at the **config layer**, where a translator between config keys and constructor arguments drops a key its siblings read — `_get_two_stage_params` dropped four (`KNOWN_ISSUES.md` § History 30) and `_get_implicit_params` drops `activation` (`SCOPE.md` §2.6).* |
| **Silent in-place mutation of caller data** | 7 | `get_pts_center_and_scale` mutates the passed array; all three in-repo callers pass `np.copy()` defensively, so the convention exists only as a habit at the call sites. *§8.0.N′ documented rather than changed the variant that depends on the argument's type: `cartilage_func._as_mesh` returns a `BoneMesh` argument unchanged, so it comes back carrying `labels` and `thickness (mm)`, and copies anything else. Nothing in NSM passes the former — `create_mesh` and `read_meshes` both produce the plain `Mesh` — so making it uniform is a behaviour change with no reported instance.* *§8.0.N closed [#55](https://github.com/gattia/nsm/issues/55), whose three sites needed three different answers and that is the finding: the class does not have one remedy. `compute_recon_loss`'s float32 downcast was **deleted** — its stated reason ('make sure the points are the same types') is false, pymskt's `pcu_sdf` casts both sides to float64 itself, so the code went with the rationale rather than being performed on a copy. The `sdf_gt` preprocess **copies**, because the clamp is its product. `interpolate_mesh` is **documented**, because carrying a mesh along the level set is the operation and a copy per call is not free — and the documentation existed already, at the private engine rather than at either public entry point, which is the failure worth remembering: a contract written in the frame the author had open.* |
| **Cache key omits a parameter that changes cached content** | 4 | *Fixed by [#19](https://github.com/gattia/nsm/issues/19) in PR #85 (§8.0.F).* `mesh_to_scale` and `uniform_pts_buffer` are in the key; `subsample` was decoupled from cached content instead of keyed; the key is a named canonical mapping with a `cache_format` version. Kept as a defect *class* because it is the one that silently served another run's data — see `KNOWN_ISSUES.md` § History 13. |
| **Import-time side effect** | 10 | §4 above. |
| **Constructed and discarded / leaked loop variable** | 3 | `train_deep_sdf_multi_head.train_deep_sdf` (only the last decoder trains), `read_meshes_get_sampled_pts`, `VAEDecoder.__init__` (the activation is built and never appended — the VAE decoder has no pointwise nonlinearity; see §7.1). *§8.0.H deleted the dead `activation=` argument and shipped the working replacement: `conv_activation`, opt-in because inserting a parameterless activation renumbers every later key inside `self.decoder`. The default (`None`) is the historical no-activation stack — the only layout any existing checkpoint fits — and is pinned by `testing/NSM/models/test_model_structure.py`. Whether turning it on helps is the retrain question, `NSM_TRAINING_IDEAS.md` Idea 13.* |
| **Constructible-but-uncallable configuration** | 5 | *Closed in `models/` by [#46](https://github.com/gattia/nsm/issues/46) (§8.0.H): `Decoder(activation='linear')` and `norm_layers` now refuse at construction, `progressive_add_depth=True` works below its last `start_epoch`, and `TwoStageDecoder()` builds — it had never been constructible, `[latent_size + 3] + dims` being a list plus a tuple. `refine_mesh.get_target_cells()` with its own defaults was the surviving instance and is closed in §8.0.I, with a test per threshold — it was the two criteria nobody passed that had never run.* Kept as a defect *class* because it is what an option matrix catches and nothing else does: `testing/NSM/models/test_model_options.py` is that matrix for this package. |

**71 of the 216 are landmines** — wrong behaviour that raises nothing and returns a
plausible number. This is the empirical argument for the plan's §7.1 ordering: a test that
asserts "it ran" catches almost none of them.

### 7.1 Worked example: the VAE decoder's missing activation

Included because the first draft of this document got it wrong, and the correction is more
interesting than the original claim.

**The defect was real.** `VAEDecoder.__init__` built `activation = activation_fn()` and never
appended it, while the two lines above it did `self.layers.append(...)` — a leaked loop
variable present from the first triplanar commit (`71df387`, Aug 2023), so no triplanar model
NSM has ever produced has had a pointwise activation. The resulting stack is
`ConvTranspose2d → norm` × N, then `Conv2d → Tanh`. `LeakyReLU` appears nowhere; the only
pointwise nonlinearity in the entire feature-plane generator is the final `Tanh`.

**`conv_activation` is the repair, and it is opt-in for a structural reason** (§8.0.H):
activations carry no parameters, but `nn.Sequential` names its children by position, so
inserting them renumbers every later key — measured on 647, `conv_activation="leaky_relu"`
fails with `Missing key(s): vae_decoder.decoder.10.weight`. The default is therefore `None`,
the historical architecture, **forever**: it is what every existing checkpoint was fitted as.
`load_model` requires the config to say which, so neither can be reached by omission.
Whether an activation *helps* — `NSM_TRAINING_IDEAS.md` Idea 13, which the rest of this
section is the argument for — was measured on real data on 2026-09-03: dropped in after
LayerNorm at the historical learning rates, ReLU and leaky ReLU are ~20% worse in held-out
ASSD on every subject, and swish trains 7% better but reconstructs no better. The retuned
case is still open; numbers and provenance in the Idea 13 entry.

**The first draft then claimed this leaves the decoder "an affine map." That is false for
the shipped models,** and the correction matters:

| `conv_norm_type` | Additivity error, eval mode | Affine? |
|---|---|---|
| `"layer"` — **both shipped models (647, 551)** | 3.74e+00 (value scale 8.44e+00) | **No** |
| `"batch"` — the `VAEDecoder` constructor default until v0.3.0 | 2.89e-07 | **Yes** |
| `conv_norm=False` | 2.92e-07 | **Yes** |

LayerNorm divides by a standard deviation computed from its own input, so it is nonlinear
in its own right and silently supplies the nonlinearity the missing activation was meant
to. The production models work, and they work by accident.

**But it is a narrow kind of nonlinearity, and the difference is what decides how much the
missing activation costs.** Only the division is nonlinear, and it is a radial projection:
direction preserved, magnitude rescaled. It cannot zero a feature out, cannot form a
decision boundary, cannot make the function piecewise. What an activation would add is
*selectivity*, and none of it is present. Three properties, each measured and each pinned by
`test_model_structure.TestWhatLayerNormActuallySupplies`, because each is one a reader will
otherwise get wrong from theory:

- **Normalization is over the whole `(C, H, W)` feature map**, so each sample gets *one*
  scale for the entire map — verified on 647: `(512,4,4) … (512,64,64)`. The ConvNeXt
  convention (over channels at each spatial position) would give a per-location gain the
  next conv could mix into multiplicative interactions across space. This is the weaker of
  the two.
- **The latent magnitude is *not* discarded.** LayerNorm is degree-0 homogeneous, so a stack
  whose first LayerNorm saw only linear maps would be blind to `‖z‖` — and then the L2 latent
  prior could shrink latents at no reconstruction cost, and interpolation would belong on the
  sphere rather than the line. Neither follows here: `fc` and the first `ConvTranspose2d`
  both carry biases, which break the homogeneity first. Measured on 647, `vae(z)` against
  `vae(2z)` differs by **1.33** on a `tanh`-bounded output.
- **The gain's data-dependence attenuates with depth.** A σ that never moves across inputs is
  a fixed affine map wearing a normalization layer's name. Over latents spanning the fitted
  production norm range (4.0 → 10.0), 647's five σ spreads are **1.71×, 1.30×, 1.15×, 1.02×,
  1.00×** — real at the first layer, gone by the last, so the deeper layers are close to fixed
  affine maps. Freezing all five statistics moves the feature planes ~20% of output range,
  but that is five layers of compounding, not a large per-layer nonlinearity.

*(Method note, since the first version of that sweep was wrong: latents drawn all at the same
norm remove the variation by construction and report 1.00× at every layer. The norms have to
vary for the measurement to mean anything.)*

**The sharper hazard the correction exposes:** with `norm_type="batch"` the model *trains*
nonlinear — batch statistics couple samples, additivity error 4.08 — and *evaluates* affine
once BatchNorm switches to running statistics. The function being fit is not in the same
expressive class as the function being deployed.

**`batch` was also the default in three of the four places that had one** — the `VAEDecoder`
and `TriplanarDecoder` signatures, `_get_triplanar_params` and the triplanar template —
against `layer` in the two_stage loader branch and defaults (the type has since been
removed, SCOPE.md §2.9) and in
`NSM/configs/default_config.json`. The value that won three of them is the one **nothing has
ever been trained with**: 647, 551, `ShapeMedKnee_2024_config.json` and the regenerated
default all say `layer`, and the default only says `layer` at all because `651a810`
regenerated it as a snapshot of the 647 run — before that the key was absent, so anything
built from the shipped default fell through to `batch`.

*Closed in §8.0.H:* `load_model` **requires** `conv_norm_type` on both branches that build a
`TriplanarDecoder`, so no config can reach a default by omission, and the templates say
`layer`. *Closed in §8.0.O (v0.3.0):* the last two defaults — `TriplanarDecoder`'s and
`VAEDecoder`'s signatures — say `layer` as well, which took a release because it changes a
public-stable signature. All four places now agree. Note what neither fixes, because torch
already does: a mismatch against a checkpoint is loud, since `BatchNorm2d` and `LayerNorm`
differ in key set *and* shape. What the silent default cost was a **fresh** run started from
the template or built by hand, inheriting a configuration nobody had trained.

In every configuration the depth buys much less than it reads as — but **not nothing, and
the distinction matters.** Composing affine maps gives an affine map, so under `"batch"`
the five-layer stack can only express what *one* transposed convolution could. The
parameters are not idle: they still decide *which* affine map, and the stacked strides give
it a large effective kernel and receptive field. What is missing is nonlinear expressivity,
not the parameters. The right statement is that the stack is over-parameterised for the
function class it can represent, not that 20M weights compute nothing.

**Method note.** The original claim came from reading the code and was reported as verified.
It took ~20 lines of `torch` to falsify. This is exactly `CLAUDE.md`'s "run the claim before
you write it" — and the same rule applies to an audit's own findings, not just to fixes.

---

## 8. Tooling defects found while mapping

Moved to [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) § Open § Tooling, which is where open defects
live. One that is structural rather than a defect, and so stays here:

**`NSM.configs` is absent from the built distribution** — no `__init__.py`, no
`package-data`. Editable installs mask it, which is why nobody has hit it. It is a
packaging property of the layout above, not a bug with a line number. `NSM.train.deprecated`
had the same property until it was deleted (`SCOPE.md` §2.2).

**Phase 2's plan to enforce docstrings through `make lint` cannot work as written**: that
job is `continue-on-error` with a large pre-existing backlog, so a new rule added to it
lands in a job that cannot fail. Docstring enforcement needs its own gating check, scoped
to the API contract.

---

## 9. The sliced sample cache

`datasets/sliced_cache.py` holds the cache layout and the batch draw. It does not import
`sdf_dataset`. Verified against the code in Nov 2026, with the branch `sliced-cache`.

**A subject is three files**, named by the hash of its cache key, in a date folder under
`loc_save`:

| File | Holds |
|---|---|
| `<hash>.rows.npy` | One float32 array, one row per sample: x, y, z, then one SDF column per surface |
| `<hash>.mesh.npz` | The mesh vertex arrays, `orig_pts_k` and `new_pts_k`. A missing surface has no entry. `norm_and_scale_all_meshes` computes the joint frame from `new_pts_k` |
| `<hash>.rows.json` | The header: layout version, column names, surface names, each group's name and length, and `key` |

**Rows are stored in groups.** The first group is the rows outside every surface. Then
comes one group per surface: the rows inside it (`sdf_k < 0`). NaN and exact zero count as
outside. `sliced_cache.group_rows` refuses a row inside two surfaces, and a present
surface with no row inside it. Each group is shuffled once, when it is written, so a
contiguous run of a group is a uniform random subset of it.

**The header holds `key`,** the dict the hash was computed from: every sampling parameter
and each source mesh's path, size and modification time. `sliced_cache.key_hash` of the
stored `key` equals `<hash>`. The mesh paths are a record of the build; nothing opens
them. The header does not hold the joint frame, which depends on which subjects are in
the dataset.

**The header is written last.** Each file is written under a temporary name and renamed.
A subject with no `rows.json` is not complete and is built again. A hit is a `rows.json`
found by `SDFSamples.find_hash`, and it reads the header only: a disk-backed dataset does
not open `rows.npy` until a batch is drawn.

**The memmap is opened inside `__getitem__`.** A mapping held on the dataset would be
shared by every DataLoader worker.

**The shuffle seed is fixed.** The same samples give the same rows wherever the meshes
are. A seed taken from `<hash>` changed the row order with the mesh paths, which are in
the key, and the training baseline then changed on every pytest run.

**`RUNS_PER_GROUP` is a module constant**, not a user option. It is the number of
contiguous runs `sliced_cache.read_group` reads per group per batch. Each run starts at a
random row and wraps around the group's end; without the wrap, rows near a group's ends
are drawn less often. The offsets come from torch's global generator, which the
DataLoader reseeds in each worker each epoch. A generator stored on the dataset would
repeat across workers.

**Two version numbers.** `CACHE_FORMAT` is in the cache key and versions the samples.
`VERSION` in `sliced_cache.py` versions the file layout, and `sliced_cache.read_header`
raises on a header of another version.

**`find_hash` looks a subject up by path**: `<hash>.rows.json` in `loc_save` and in each
folder directly inside it (the date folders). It does not list the cache files, so the
cost of a lookup does not grow with the number of subjects. A cache file nested deeper
than a date folder is not found.

**A `<hash>.npz` from before the sliced cache is converted on a hit** by
`datasets/_npz_cache_migration.py`, which is transitional and states when to delete it.
The `.npz` is deleted after the header is written. A job running older code that reads
the same cache then finds its `.npz` files gone.
