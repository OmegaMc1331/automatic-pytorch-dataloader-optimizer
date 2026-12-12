# APDO Short Descriptions

## One-line repository / package description (152 characters)

Automatic PyTorch DataLoader benchmarking and configuration optimization with independent statistical validation and lifecycle-aware performance estimates.

## Two-sentence technical summary

APDO is a measurement-driven PyTorch `DataLoader` configuration optimizer (`pip install apdo==1.0.0`) that benchmarks candidate settings for `num_workers`, `pin_memory`, `prefetch_factor`, and `persistent_workers` directly on your machine. It separates search from independent paired statistical validation, tracks full worker lifecycle and optimization costs, and retains your original configuration whenever a gain is not confirmed.

## Social / directory blurb (under 280 characters)

APDO v1.0.0 (MIT, PyPI: `apdo`): benchmark PyTorch DataLoader settings on your actual host with independent paired statistical validation, lifecycle-aware sustained vs amortized metrics, and offline JSON/HTML reports. https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer
