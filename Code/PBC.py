
#            r"udp_results/udp_oxf_06lam.pt",
#            r"udp_results/udp_flower102_06lam.pt",
#            r"udp_results/udp_dtd_06lam.pt",
#            r"udp_results/udp_cars_06lam.pt",
#            r"udp_results/udp_caltech256_06lam.pt",
#            r"udp_results/udp_food_06lam.pt",
#            r"udp_results/udp_imagenet_06lam.pt"
#            r"udp_results/udp_cifar10_06lam.pt"    
#            r"udp_results/udp_stl_06lam.pt"    
#            r"udp_results/udp_caltech101_06lam.pt"
#            r"udp_results/udp_cifar100_06lam.pt"
from __future__ import print_function
import argparse
import os
import random
import logging
import time
import XTransferBench
import XTransferBench.zoo
import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
from replace import clip
from models.prompters import TokenPrompter, NullPrompter
from utils import *
from attacks import *
from func import clip_img_preprocessing, multiGPU_CLIP
mu = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3,1,1).cuda()
std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3,1,1).cuda()
upper_limit = ((1 - mu) / std)
lower_limit = ((0 - mu) / std)
device = "cuda" if torch.cuda.is_available() else "cpu"


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluate', type=bool, default=True) # eval mode
    parser.add_argument('--batch_size', type=int, default = 128 )
    parser.add_argument('--num_workers', type=int, default = 8 )

    #dtd、cifar10、Caltech101、STL10、flowers102、oxfordpet、
    #Caltech256、Food101、ImageNet、tinyImageNet,cifar10
    parser.add_argument('--dataset', type=str, default='Caltech101')
    parser.add_argument('--root', type=str, default='./data')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--victim_resume', type=str, default=None)
    parser.add_argument('--udp_resume',type=str, default = None )
    parser.add_argument('--cache',type=str,default='./cache')
    # attack
    parser.add_argument('--test_attack_type', type=str, default="pgd", choices=['pgd', 'CW', 'AA','uap'])
    parser.add_argument('--test_eps', type=float, default=4)
    parser.add_argument('--test_stepsize', type=float, default=1)
    parser.add_argument('--test_numsteps', type=int, default=10)
    # defense 
    parser.add_argument('--udp_eps', type=float, default=14)
    parser.add_argument('--udp_stepsize', type=float, default=1)
    parser.add_argument('--udp_epochs', type=int, default=5)
    parser.add_argument('--lambda_orth', type=float, default=0.6)
    parser.add_argument('--save_dir', type=str, default='./udp_results')
    args = parser.parse_args()
    return args

# 1. Spatial augment
def spatial_aug(img, size=224):
    C, H, W = img.shape
    # random resized crop (approx)
    scale = torch.empty(1).uniform_(0.5, 1.0).item()
    new_h = int(H * scale)
    new_w = int(W * scale)
    top = torch.randint(0, max(1, H - new_h + 1), (1,)).item()
    left = torch.randint(0, max(1, W - new_w + 1), (1,)).item()
    crop = img[:, top:top+new_h, left:left+new_w].unsqueeze(0)
    resized = F.interpolate(crop, size=(H, W), mode='bilinear', align_corners=False).squeeze(0)
    # random horizontal flip
    if torch.rand(1).item() > 0.5:
        resized = torch.flip(resized, dims=[2])
    return resized
# 2. Bit depth reduction
def bit_depth_reduction(img, bits=3, mode='round'):
    interval = 2 ** (8 - bits)

    x = (img * 255.0) / interval
    if mode == 'floor':
        x = torch.floor(x)
    elif mode == 'round':
        x = torch.round(x)
    elif mode == 'ceil':
        x = torch.ceil(x)

    x = x * interval / 255.0
    return torch.clamp(x, 0, 1)
# 3. JPEG-like compression 
def jpeg_like(img, strength=0.5):
    blur = F.avg_pool2d(img.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
    noise = torch.randn_like(img) * strength * 0.02
    return torch.clamp(blur + noise, 0, 1)
# 4. Gaussian noise
def add_noise(img, sigma=0.1):
    return torch.clamp(img + torch.randn_like(img) * sigma, 0, 1)
# 5. Frequency filtering
def gaussian_filter(img):
    return F.avg_pool2d(img.unsqueeze(0), 3, 1, 1).squeeze(0)
def median_like(img):
    # approx median using max+min blend (cheap substitute)
    max_p = F.max_pool2d(img.unsqueeze(0), 3, 1, 1)
    min_p = -F.max_pool2d(-img.unsqueeze(0), 3, 1, 1)
    return ((max_p + min_p) / 2).squeeze(0)
# 6. mix
def multi_view_32(img):
    views = []
    views.append(img)
    for _ in range(3):
        views.append(spatial_aug(img))
    for m in ['floor', 'round', 'ceil']:
        views.append(bit_depth_reduction(img, bits=3, mode=m))
    for s in [0.3, 0.5, 0.8]:
        views.append(jpeg_like(img, strength=s))
    for _ in range(6):
        views.append(add_noise(img, sigma=0.1))
    views.append(gaussian_filter(img))
    views.append(F.avg_pool2d(img.unsqueeze(0), 5, 1, 2).squeeze(0))  # mean-like
    views.append(median_like(img))
    return torch.stack(views, dim=0)

def multi_view_32_batch(batch):
    return torch.stack([multi_view_32(img) for img in batch], dim=0)

def patch_shuffle(img, patch_size=16):
    C, H, W = img.shape
    patches = img.unfold(1, patch_size, patch_size)
    patches = patches.unfold(2, patch_size, patch_size)
    nH, nW = patches.shape[1], patches.shape[2]
    patches = patches.permute(1, 2, 0, 3, 4).contiguous()
    patches = patches.view(-1, C, patch_size, patch_size)
    idx = torch.randperm(patches.shape[0]).to(img.device)
    shuffled = patches[idx]
    shuffled = shuffled.view(nH,nW,C,patch_size,patch_size)
    shuffled = shuffled.permute(2,0,3,1,4).contiguous()
    shuffled = shuffled.view(C, H, W)
    return shuffled

def padding_transform(img, pad_ratio):
    C, H, W = img.shape
    pad_h = int(H * pad_ratio)
    pad_w = int(W * pad_ratio)
    padding = (pad_w, pad_w, pad_h, pad_h)
    img_pad = F.pad(img.unsqueeze(0),padding,mode='reflect')
    img_pad = F.interpolate(img_pad,size=(H, W),mode='bilinear',align_corners=False)
    return img_pad.squeeze(0)


def padding_batch(batch, pad_ratio):
    padded_list = []
    for img in batch:
        padded_list.append(padding_transform(img, pad_ratio))
    return torch.stack(padded_list,dim=0)

def train_udp(args, train_loader,model,prompter,add_prompter,):
    print('\nTraining Universal Defense Perturbation...\n')
    key=0
    model.eval()
    prompter.eval()
    add_prompter.eval()
    universal_delta = torch.zeros(1,3,224,224).cuda()

    universal_delta.uniform_( -args.udp_eps,args.udp_eps)
    universal_delta.requires_grad = True
    optimizer = torch.optim.Adam([universal_delta],lr=args.udp_stepsize )

    criterion_attack = torch.nn.CrossEntropyLoss(reduction='sum').cuda()
    texts = get_text_prompts_val([train_loader.dataset], [args.dataset])[0]
    text_tokens = clip.tokenize(texts).cuda()
    prompt_token = add_prompter()

    for epoch in range(args.udp_epochs):
        epoch_loss = 0.
        pbar = tqdm(train_loader)

        for images, target in pbar:
            key=key+1
            if key==31:
                return universal_delta.detach()
            images = images.cuda()
            target = target.cuda()
            with torch.enable_grad():
                adv_delta = attack_pgd(args,prompter,model,None,None,add_prompter,criterion_attack,images,target,args.test_stepsize,
                                       args.test_numsteps,'l_inf',text_tokens=text_tokens,epsilon=args.test_eps,dataset_name=args.dataset)
            attacked_images = images + adv_delta
            attacked_images = clamp(attacked_images, lower_limit,upper_limit )

            # Add UDP
            defended_images = attacked_images + universal_delta

            defended_images = clamp(defended_images,lower_limit,upper_limit)
            # Clean Features
####prto-----------------------------------------------------------------------------------------------------------------------
            with torch.no_grad():
                imgs_trans=multi_view_32_batch(images)
                B, V, C, H, W = imgs_trans.shape
                imgs_flat = imgs_trans.view(B * V, C, H, W)
                feats = model.module.encode_image(
                    prompter(clip_img_preprocessing(imgs_flat)),prompt_token)
                feats = feats.view(B, V, -1)
                # X_ori_reps = feats.mean(dim=1)
                feats = F.normalize(feats, dim=-1)
                sim_matrix = torch.matmul(feats,feats.transpose(1, 2))
                scores = sim_matrix.mean(dim=-1)
                weights = torch.softmax(scores,dim=1).unsqueeze(-1)
                X_proto = (weights * feats).sum(dim=1)
                X_proto = F.normalize(X_proto, dim=-1)
                X_ori_reps = X_proto
# # -----------------------------------------------------------------------------------------------------------------------
            # with torch.no_grad():
            #     X_ori_reps = model.module.encode_image(
            #         prompter(
            #             clip_img_preprocessing(images)
            #         ),
            #         prompt_token
            # )
                X_att_reps = model.module.encode_image(
                    prompter(
                        clip_img_preprocessing(attacked_images)
                    ),
                    prompt_token
                )
            # Defended Features
            X_def_reps = model.module.encode_image(prompter(clip_img_preprocessing(defended_images) ),prompt_token)
            #Losses
            loss_clean = -F.cosine_similarity(X_def_reps,X_ori_reps,dim=-1).mean()
            loss_att = -F.cosine_similarity(X_def_reps,X_att_reps,dim=-1).mean()
#             # Gradient Surgery
            grad_clean = torch.autograd.grad(loss_clean,universal_delta,retain_graph=True )[0]
            grad_att = torch.autograd.grad(loss_att,universal_delta,retain_graph=False)[0]
            g1 = grad_clean.view(1, -1)
            g2 = grad_att.view(1, -1)
            dot = (g2 * g1).sum(dim=1, keepdim=True)
            norm_g1_sq = (g1 * g1).sum(dim=1, keepdim=True) + 1e-8
            proj = dot / norm_g1_sq
            g2_orth = g2 - proj * g1
            g2_orth = g2_orth.view_as(grad_att)
            ###abc
            final_grad = grad_clean - args.lambda_orth * g2_orth
            final_grad = final_grad / (torch.norm(final_grad) + 1e-8)

            # Update
            optimizer.zero_grad()
            universal_delta.grad = final_grad
            optimizer.step()


            # Projection
            universal_delta.data = torch.clamp(universal_delta.data,-args.udp_eps,args.udp_eps)
            epoch_loss += (loss_clean.item() - loss_att.item())
            pbar.set_description(f'Epoch {epoch+1} Loss {epoch_loss:.4f}')

        save_path = os.path.join(args.save_dir,f'udp_epoch_{epoch+1}.pt')
        torch.save(universal_delta.detach(),save_path)
        print(f'Saved UDP to {save_path}')
    return universal_delta.detach()



# val
def entropy_from_logits(logits):
    prob = torch.softmax(logits, dim=-1)
    entropy = -(prob * torch.log(prob + 1e-12)).sum(dim=-1)
    return entropy

def validate_udp(args,val_loader,model,prompter,add_prompter,universal_delta,train_loader,):
    print('\nEvaluating UDP Defense...\n')
    model.eval()
    criterion_attack = torch.nn.CrossEntropyLoss(reduction='sum').cuda()

    top1_clean = AverageMeter('Clean', ':6.2f')
    top1_adv = AverageMeter('Adv', ':6.2f')
    top1_udp = AverageMeter('UDP', ':6.2f')
    top1_udp_clean = AverageMeter('UDP', ':6.2f')

    texts = get_text_prompts_val(
        [train_loader.dataset],
        [args.dataset]
    )[0]
    text_tokens = clip.tokenize(texts).cuda()
#abc
    prompt_token = add_prompter()
    # attacker = XTransferBench.zoo.load_attacker('linf_non_targeted', 'cpgc_clip_vit_b16_flicker30k')
    # attacker = XTransferBench.zoo.load_attacker('linf_non_targeted', 'xtransfer_large_linf_eps12_non_targeted')
    # attacker = XTransferBench.zoo.load_attacker('unrestricted_non_targeted', 'advclip_clip_vit_b16_nus_wide')
    for images, target in tqdm(val_loader):

        images = images.cuda()
        target = target.cuda()
        # print("target min:", target.min().item())
        # print("target max:", target.max().item())

        # Clean
        with torch.no_grad():

            output_clean, _, _, _ = multiGPU_CLIP(None,None,None,
                model,prompter(clip_img_preprocessing(images)),
                text_tokens=text_tokens,prompt_token=None,
                dataset_name=args.dataset)

            acc_clean = accuracy(output_clean,target,topk=(1,))

            top1_clean.update(acc_clean[0].item(),images.size(0))


        # Generate adversarial samples
        if args.test_attack_type == "pgd":
            adv_delta = attack_pgd(args,prompter,model,None,None,add_prompter,
                criterion_attack,images,target,args.test_stepsize,args.test_numsteps,
                'l_inf', text_tokens=text_tokens,epsilon=args.test_eps,dataset_name=args.dataset)       
            attacked_images = images + adv_delta
            attacked_images = clamp(attacked_images,lower_limit,upper_limit)
        elif args.test_attack_type == "CW":

            adv_delta = attack_CW(args,prompter, model, None, None,add_prompter,
                criterion_attack,images, target,text_tokens,args.test_stepsize,
                args.test_numsteps, 'l_inf', epsilon=args.test_eps) 
            attacked_images = images + adv_delta
            attacked_images = clamp(attacked_images,lower_limit,upper_limit)
        elif args.test_attack_type == "AA":
            adv_delta = attack_auto(args,prompter, model, None, None,add_prompter,
                criterion_attack,images,target, args.test_stepsize, args.test_numsteps,
                'l_inf',text_tokens=text_tokens,epsilon=args.test_eps,
                dataset_name=args.dataset,
            )
            attacked_images = images + adv_delta
            attacked_images = clamp(attacked_images,lower_limit,upper_limit )

        # Adversarial Accuracy
        with torch.no_grad():
            output_adv, _, _, _ = multiGPU_CLIP(None,None,None,model,
                prompter(clip_img_preprocessing(attacked_images) ),
                text_tokens=text_tokens,prompt_token=None,dataset_name=args.dataset)
            acc_adv = accuracy(output_adv,target,topk=(1,))
            top1_adv.update(acc_adv[0].item(),images.size(0))

        # UDP Defense
        defended_images = attacked_images + universal_delta
        defended_images_clean = images + universal_delta
        defended_images = clamp(defended_images, lower_limit,upper_limit )

        defended_images_clean = clamp(defended_images_clean,lower_limit, upper_limit)
        with torch.no_grad():
            output_udp, _, _, _ = multiGPU_CLIP(None,None,None,
                model,prompter(clip_img_preprocessing(defended_images)),
                text_tokens=text_tokens,prompt_token=None,dataset_name=args.dataset)
        with torch.no_grad():
            output_udp_clean, _, _, _ = multiGPU_CLIP(None, None,None,
                model,prompter(clip_img_preprocessing(defended_images_clean) ),
                text_tokens=text_tokens,prompt_token=None, dataset_name=args.dataset)
 
            acc_udp = accuracy(output_udp,target,topk=(1,))
            acc_udp_clean = accuracy(output_udp_clean,target,topk=(1,) )
            top1_udp.update(acc_udp[0].item(),images.size(0))

            top1_udp_clean.update(acc_udp_clean[0].item(),images.size(0))
# #----------------------------------------------------------------------------------------
    print('\n*********************************')
    print(f'Clean Acc : {top1_clean.avg:.2f}')
    print(f'Adv Acc   : {top1_adv.avg:.2f}')
    print(f'UDP Acc   : {top1_udp.avg:.2f}')
    print(f'UDP Acc   : {top1_udp_clean.avg:.2f}')
    print('*********************************\n')

def main():
    args = parse_options()
    os.makedirs(args.save_dir, exist_ok=True)
    # seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


    # epsilon normalization

    args.test_eps /= 255.
    args.test_stepsize /= 255.

    args.udp_eps /= 255.
    args.udp_stepsize /= 255.


    # model

    model, _ = clip.load('ViT-B/32',device,jit=False,prompt_len=0 )
    for p in model.parameters():
        p.requires_grad = False
    convert_models_to_fp32(model)
    if args.victim_resume:

        model = load_checkpoints2(args,args.victim_resume,model,None)

    model = torch.nn.DataParallel(model).cuda()
    model.eval()
    prompter = NullPrompter()
    add_prompter = TokenPrompter(0)
    prompter = torch.nn.DataParallel(prompter).cuda()
    add_prompter = torch.nn.DataParallel(add_prompter).cuda()

    # dataset
    imagenet_root = 'data/imagenet-1k'
    tinyimagenet_root = 'data/tiny-imagenet-200'
    args.imagenet_root = imagenet_root
    args.tinyimagenet_root = tinyimagenet_root
    train_dataset, train_loader = load_train_dataset(args,args.dataset)
    val_dataset, val_loader = load_val_dataset( args,args.dataset )

    # train udp
    if args.udp_resume is not None:
        print(f'\nLoading UDP from {args.udp_resume}\n')
        universal_delta = torch.load(args.udp_resume).cuda()

    else:
        universal_delta = train_udp(args,train_loader,model,prompter,add_prompter,)

# #随机扰动的实验-----------------
#     rand_delta = torch.empty_like(universal_delta).uniform_(
#     -args.udp_eps,
#     args.udp_eps
# )
#     universal_delta = rand_delta
# #-----------------------------------------------
    save_path = os.path.join(
        args.save_dir,
        'universal_udp_final.pt'
    )
    torch.save(universal_delta, save_path)
    print(f'Final UDP saved to {save_path}')
    # validate
    validate_udp(args,val_loader, model,prompter,add_prompter, universal_delta,train_loader,)
# RUN


if __name__ == '__main__':
    main()

