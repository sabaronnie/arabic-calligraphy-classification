# Colab notes, Dec 6: rebuild script, experiment library, extra configs, ensemble analysis

In the project these are two docs (colab_07 and colab_08). Their code is saved as runnable files in the code/ folder of this package, character for character: code/prep.py, code/lib.py (includes the four configs added later), code/ensemble_analysis.py. This file keeps the explanatory text that went with them.

## colab_07: rebuild prep.py and experiment library lib.py
To restore after a wipe: put duwat.parquet in /content/work, write the two files, then `exec(open(W+'/prep.py').read(), globals())` and start `job_all` in a thread; afterwards `exec(open(W+'/lib.py').read(), globals())`.

Results of the first run of prep.py (Dec 6, new Colab account, T4):
- single-style images 1,252, groups 564, largest group 52, singletons 457, holdout 241.
- rebuilt manifest_frozen.csv sha256 = b318ae3d2c220987358feaa1957db62b890c2a8e17864d40b8c66ab0cda9d31f = MATCH with the original (so holdout and dev folds are unchanged).
- arrays: img224.npy (1,252 union crops, letterboxed, pad (124,116,104)), img224_lcn.npy (1,252, single channel local-contrast-normalised), lines224.npy and lines224_lcn.npy (1,801 rows: 1,595 line crops + 206 union crops for images with more than one line), lines.csv (crop_id, image_idx, image_id, n_lines, kind line/union, j, rank by area (union = -1), x0..y1, area_frac, aspect).
- Per-crop ids: crop_id = <image_id>__L<j> (line j of that image) or <image_id>__U (union). Every crop row carries image_idx (row in manifest_frozen.csv), so it inherits the parent image's group, holdout flag and fold columns (looked up through the manifest). The line crops of one image can therefore never be split across train and test.
- Training with line crops: items per image are capped at K (default 4, largest by area); each image gets equal total sampling weight inside its class (weight 1/(class image count x kept crops of that image)); predictions of an image's crops are averaged as the mean of log-probabilities and the image is scored once, so numbers stay comparable with the union-crop baseline.
- Local contrast normalisation (lcn): grayscale, subtract Gaussian-blurred local mean (sigma 5 px at 224), divide by local std + 0.05, clip to +-3, map to 0..255, letterbox with mid-grey 128.

lib.py configs: base224 (the baseline recipe: DINOv2-base, last 4 blocks + final norm at lr 2e-5, head lr 1e-3, AdamW wd 0.05, OneCycle 15 percent, 8 epochs, batch 32, balanced sampling, light augmentation, fp16, seed 1000*seed+fold); strong224 (random-resized crop scale 0.7-1, random channel shuffle, random grayscale, stronger colour and gamma jitter, invert p 0.1, blur, noise up to sd 0.08); gray224 (grayscale input at train and test); lcn224 (local-contrast-normalised input); lines224_k4 (line crops, at most 4 per image); lines224_k4u (line crops plus the union crop for multi-line images). Start with run_queue(jobs) in a thread, jobs = [(CFGS[name], seed), ...]; results in cv_exp.csv, probabilities in oof_<name>_s<seed>_f<fold>.npy (image level) and oofc_... (crop level for the line configs); summarize(names, base) gives pooled dev macro-F1 and the paired group-bootstrap difference against the base config.

Note on the Colab helper: the notebook wrapper indents code it is given, so scripts are written with `textwrap.dedent(r'''...''')` before being saved and exec'd.

## colab_08: extra configs, 448 arrays, ensemble analysis, browser helpers
- 448 px arrays: `threading.Thread(target=lambda: stage_arrays(448), daemon=True).start()` writes img448*.npy and lines448*.npy.
- Config additions (already inside code/lib.py): d224_b8 (nblk=8), d224_ep15 (ep=15), c224_b4 (model='clip'), d448_b4 (arr='img448', bs=16).
- Queue used: `jobs = [(CFGS[n], s) for s in (0, 1, 2) for n in ['d224_b8', 'd224_ep15', 'c224_b4', 'd448_b4']]` and `threading.Thread(target=run_queue, args=(jobs, None, 'exp2.log'), daemon=True).start()`; ends with 'QUEUE DONE' in exp2.log. Seeds 0-2 of all four configs were run on the rebuilt VM so every number in the Dec 6 tables comes from the same machine and folds.
- Ensemble + paired bootstrap analysis: code/ensemble_analysis.py (writes /content/work/summary4.txt).
- Browser-REPL helpers used to drive Colab: `globalThis.PG` (page from `(await browser.tabs.get(id)).page`; avoid tabs.get in routine polls, it dumps a huge snapshot); `globalThis.rq(pythonCode, waitMs)` (base64-wraps code, types it into the notebook cell, returns the output; insertText limit 20,000 characters so large files go in parts; REPL calls time out after about 45 s so long jobs run in background threads that write files). A "Runtime disconnected" dialog appears when the browser pane is hidden and is often a false alarm: check `uptime` and `ls /content/work`, then click Reconnect in the md-dialog. A real wipe happened on Dec 5 and once on the new account.
