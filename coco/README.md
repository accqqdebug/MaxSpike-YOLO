# MaxSpike-YOLO on MS COCO

RGB detector for COCO 2017. Run commands from this directory on Linux with an NVIDIA GPU. The Gen1 event implementation has a separate environment and entry point at the repository root.

## Environment and data

The training server used Python 3.8, PyTorch 2.0.0 and torchvision 0.15.1 with CUDA 11.8. Install CUDA 11.8 and expose its libraries to CuPy, then run:

    python -m pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
    python -m pip install -r requirements.txt
    export COCO_ROOT=/path/to/coco2017
    export COCO_TEST_ZIP=/path/to/test2017.zip

COCO_ROOT contains train2017/, val2017/ and annotations/instances_{train,val}2017.json. Test export uses the official 40,670-image archive. Predictions are written to test2017_predictions.zip.

## Train and evaluate

    python train.py
    python evaluate.py best.pt --split val2017
    python evaluate.py best.pt --split test2017

Training resumes automatically from last.pt in the working directory. For the continuation used on the training server, start with an empty output directory (or clean checkout), set COCO_PARENT_CHECKPOINT to the preceding RGB model checkpoint with a model state dictionary, then run train.py. All core parameters come from that checkpoint. Without either checkpoint, the entry point initializes the detector from scratch. The repository provides code; the historical COCO parent and trained weights are separate inputs.

Inputs are letterboxed to 384 x 512. RGB and luminance form four channels, with three differently smoothed observations per image. model.py combines the original and horizontally flipped feature pyramids, then applies the RGB-adapted 0124 proposal head. rgb_detail.py implements the detail branch and RGB consistency loss; native_branch_fcbr.py computes the frequency loss from the classification and regression features during training. models/ and object_detection_module.py contain the spiking detector. The upstream license is included in LICENSE.

The loader visits all 118,287 training images per epoch. AdamW uses two images per batch and accumulates four batches. The trainer selects best.pt by epoch training loss. Once the 13-epoch loss plateau criterion in train.py is met, it evaluates the 5,000 validation images and exports test predictions. COCO test-dev scoring requires external submission.
