# Prototype-Guided Bidirectional Counterattack 🚀
**Accepted at AAAI 2027 (Main Technical Track).**
The following is the implementation code for our work: **"[One Perturbation Is All You Need: Universal Test-Time Defense for CLIP via Prototype-Guided Bidirectional Optimization](https://arxiv.org/abs/2612.13157)"**.


## Abstract
Vision-language models (VLMs) are vulnerable to adversarial attacks, highlighting the need for effective defense mechanisms. Recently, test-time defenses have gained attention for protecting deployed models without retraining. However, existing test-time defense methods primarily rely on sample-wise adaptive restoration, which introduces substantial inference overhead and limits practical deployment. In this work, we observe that although adversarial perturbations vary in the pixel space, they induce highly consistent directional shifts across different samples in the visual-semantic embedding space, revealing a shared directional pattern of semantic degradation. Motivated by this observation, we propose a novel universal test-time defense framework that counteracts adversarial perturbations via Prototype-guided Bidirectional Counterattack (PBC). The proposed method leverages the shared adversarial shift across samples to learn a universal recovery direction that simultaneously guides adversarial examples toward robust semantic prototypes and pushes defended representations away from adversarial features, thereby enabling semantic recovery and mitigating adversarial shifts. Extensive experiments across 13 datasets and 6 attacks demonstrate that PBC improves robust accuracy by an average of 10.41% over the best-performing sample-wise counterattack baseline, with gains of up to 28.48%, while exhibiting strong cross-attack and cross-task generalization without model retraining or sample-wise optimization during inference.

## 📂 Data Preparation
Please download and unzip all the raw datasets into `./data`. It's okay to skip this step because `torchvision.datasets` will automatically download (most of) them as you run the code if you don't already have them.

## ⚙️ Environment
Set up the environment according to the following configuration.
```bash
conda env create -f environment.yml
conda activate PBC
pip install -r requirements.txt
```

## 🚀 RUN
The main experiments can be run using `Code/PBC.py`.

```bash
conda activate PBC
python Code/PBC.py --test_attack_type 'pgd' --test_eps 4 --test_stepsize 1 --test_numsteps 10 --udp_eps 14 --udp_stepsize 1 --udp_epochs 5 --lambda_orth 0.6
```
The defensive perturbations will be saved in `Code/udp_results`.


## 📖 Reference
```
@misc{PBC,
      title={One Perturbation Is All You Need: Universal Test-Time Defense for CLIP via Prototype-Guided Bidirectional Optimization}, 
      author={Zekun Li and Ziqi Zhou and Yuhang Zhou and Li Zheng and Yufei Song and Shangwei Guo and Tao Xiang},
      year={2026},
      eprint={2612.13157},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.13157}, 
}
```


## 🙏 Acknowledgement
Our code is built upon the open-source implementations of [TTC (CVPR-2025)](https://github.com/Sxing2/CLIP-Test-time-Counterattacks) and  [DOC (AAAI-26)](https://github.com/bookman233/DOC). We sincerely thank the authors for their excellent work. We also kindly ask you to consider citing their papers when using our code:
```
@inproceedings{TTC,
  title={Clip is strong enough to fight back: Test-time counterattacks towards zero-shot adversarial robustness of clip},
  author={Xing, Songlong and Zhao, Zhengyu and Sebe, Nicu},
  booktitle={Proceedings of the 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR'25)},
  pages={15172--15182},
  year={2025}
}
@inproceedings{DOC,
  title={Diversifying Counterattacks: Orthogonal Exploration for Robust CLIP Inference},
  author={Jiang, Chengze and Dong, Minjing and Shi, Xinli and Gui, Jie},
  booktitle={Proceedings of the 40th AAAI Conference on Artificial Intelligence (AAAI'26)},
  volume={40},
  number={7},
  pages={5359--5368},
  year={2026}
}
```

