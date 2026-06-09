# SMPLify Pose Prior

Place `gmm_08.pkl` here to enable the Max-Mixture GMM pose prior.

Download from the official SMPLify release:
    https://smplify.is.tue.mpg.de/  → "Pose prior" (~5 MB)

Without this file the pipeline falls back to a simpler L2 prior automatically.
Pass `--prior_type gmm` to activate it once the file is present.
