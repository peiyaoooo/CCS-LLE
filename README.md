# CCS-LLE
Official Code for "Low-Light Color Imaging via Cross-Camera Synthesis"

## Low-light color imaging via cross-camera synthesis
This is an official source code of Guo et al., "Low-light color imaging via cross-camera synthesis." IEEE Journal of Selected Topics in Signal Processing 16.4 (2022): 828-842.

## Requirements
We tested our approach using the below environment. We recommend using docker to avoid any hassles. The docker image could be downloaded from [here](https://pan.baidu.com/s/11XZlAWDJbgNcG7nPpmtnvw).

- Cuda 10.1
- pytorch==1.3.0
- [PWCNet](https://github.com/NVlabs/PWC-Net) (included). The PWCNet with GPU computation is based on  [Choi et al's work](https://github.com/POSTECH-CVLab/HighQualityFrameInterpolation/tree/master/models/PWCNet). We thank the authors for open-sourcing their code.
- [PWCNet for CPU](https://github.com/NVlabs/PWC-Net) (added recently for compatibiltiy). The correlation layer in PWCNet with CPU computation is based on  [Chen et al's work](https://github.com/NYCU-MAPL/MaskCRT/blob/main/util/correlation.py). We thank the authors for open-sourcing their code.
- ...

Note: This project was originally developed on NVIDIA 2080Ti GPU with CUDA 10.1. Due to incompatibility with the compute capability of newer GPUs (e.g., 3090), a mechanism has been implemented to automatically switch to CPU computation when advanced GPUs are detected. You can conduct ``` python test_device.py``` to check the GPU compatibility.

## Test with the pre-trained network
1. Check the file of the pretrained network. ```./ckpt/```
2. Load your dataset and generate the txt for test lists. For instance:
We add partial test sets in the docker image. They locate in ```/workspace/data``` and the corresponding paths are recorded in the ```./test_pair_list.txt```.
3. Run ```test-3ref-clean.py```.  For instance:
```
python test-3ref-clean.py
```
4. Check the output folder to see input images and reconstruced images. ```result/xxx/input-mono-xxxx.png``` indicates the input HSR image from  mono camera,  ```result/xxx/input-color-xxxx.png```indicates the input  LSR image from color camera,  ```result/xxx/fake-xxxx.png``` indicates the reconstructed HSR color image for mono camera,   and ```result/xxx/fake-color-xxxx.png``` indicates the reconstructed HSR color image for color camera,.

5. Quantitatively measure the solution performance. Run ```quantitative_result_clean.py```

## Training the Network
TO DO

## Trying with other datasets
You can load your own dataset under the gudiance of ```loadDataset.py``` .

## Acknowledgements​
We sincerely appreciate the  authors for open-sourcing their code ([HighQualityFrameInterpolation](https://github.com/POSTECH-CVLab/HighQualityFrameInterpolation/tree/master),[MaskCRT](https://github.com/NYCU-MAPL/MaskCRT/tree/main),[HDRNet](https://github.com/google/hdrnet)). Their works have provide excellent resources for the community, enabling further research and applications.

## Citation
Please cite our work if you use CCS for low light color imaging.
```bib
@article{guo2022low,
  title={Low-light color imaging via cross-camera synthesis},
  author={Guo, Peiyao and Asif, M Salman and Ma, Zhan},
  journal={IEEE Journal of Selected Topics in Signal Processing},
  volume={16},
  number={4},
  pages={828--842},
  year={2022},
  publisher={IEEE}
}
```
## Contact
Please contact me if there is any question (peiyao@smail.nju.edu.cn)

