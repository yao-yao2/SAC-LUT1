# Usage
## Dataset
| task             | training dataset                                      | testing dataset                                                                                                                               |
| ---------------- | ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| super-resolution | [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)    | Set5, Set14, [BSDS100](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/), Urban100, [Manga109](http://www.manga109.org/en/)   | |

1. Train the network
```sh
cd /home/ubuntu/.../

python 1_train_model.py \
    --model SPF_LUT_net \
    --scale 4 \
    --modes s \
    --expDir ../../models/spf_lut_autolut \
    --trainDir /home/ubuntu/data/DIV2K \
    --valDir /home/ubuntu/data/SRBenchmark \
    --batchSize 2 \
    --sample-size 5
```

2. Export to LUT

```sh
python 2_compress_lut_from_net.py \
    --expDir ../models/spf_lut_autolut/ \
    --scale 4 \
    --modes s \
    --sample-size 5 \
    --loadIter 200000 \
    --lutName spf_lut_light
```

3. Finetune LUTs

```sh
python 3_finetune_compress_lut.py \
    --model SPF_LUT_DFC \
    --scale 4 \
    --modes s \
    --expDir ../models/spf_lut_autolut/ \
    --trainDir /home/ubuntu/data/DIV2K \
    --valDir /home/ubuntu/data/SRBenchmark \
    --sample-size 5 \
    --load_lutName spf_lut_light\
    --batchSize 2 
```

You'll be able to see the PSNR values in the process of finetuning.


Acknowledgments
·SR-LUT  (https://github.com/yhjo09/SR-LUT)
·MuLUT   (https://github.com/ddlee-cn/MuLUT)
·SPF-LUT   (https://github.com/leenas233/DFC)
·Auto-LUT  (https://github.com/SuperKenVery/AutoLUT)