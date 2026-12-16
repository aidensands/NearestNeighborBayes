# NearestNeighborBayes
A embedding conditioned energy model for nearest neighbor parameter inference
## Introduction
This repo contains an embedding conditioned energy model that tries to infer the nearest neighbor parameters for RNA secondary structure prediction. It does this using embeddings from RNA-FM, a foundation model which feeds the model sequence context during inference. At the time of writing this README, this model improves the calibration of the original parameters and improves performance on some functional families of RNA. 
## Use
To demo this code, download the dependencies and run the test script. We assume that for structure prediction you have ground truth labeled structures. We use the bpRNA-1m dataset, downloading the dot bracket files for your dataset will allow you to point our tool at it.
### Install Dependencies
*Using Standard `pip`*

`pip install -r requirements.txt`

*using `uv`*

`uv sync`
### Run the Code
``python turner_embedding.py your_dbn_dir --n 1000 --max_per_source 250 --cluster_split 0.2 --no_mask  --max_len 300 --out your_out_dir --n 2000 ``