# nanoGPT

A clean and hackable implementation of a Generative Pre-trained Transformer (GPT), inspired by Andrej Karpathy's nanoGPT.

> Attention is all you need

---

```bash
python train.py

2.797377 M parameters
step 0: train loss 4.1899, val loss 4.1900
step 250: train loss 2.1698, val loss 2.2011
step 500: train loss 1.8259, val loss 1.9554
step 750: train loss 1.6798, val loss 1.8620
step 1000: train loss 1.6138, val loss 1.7843
step 1250: train loss 1.5555, val loss 1.7431
step 1500: train loss 1.5107, val loss 1.6971
step 1750: train loss 1.4860, val loss 1.6620
step 2000: train loss 1.4596, val loss 1.6430
step 2250: train loss 1.4367, val loss 1.6134
step 2500: train loss 1.4081, val loss 1.5881
step 2750: train loss 1.4049, val loss 1.6152
step 3000: train loss 1.3793, val loss 1.5743
step 3250: train loss 1.3800, val loss 1.5823
step 3500: train loss 1.3585, val loss 1.5803
step 3750: train loss 1.3537, val loss 1.5709
step 4000: train loss 1.3485, val loss 1.5578
step 4250: train loss 1.3318, val loss 1.5523
step 4500: train loss 1.3178, val loss 1.5553
step 4750: train loss 1.3188, val loss 1.5457
step 4999: train loss 1.3147, val loss 1.5405

Saw you betiban'd.

GLOUCESTER:
He must about with your love the ears purpose;
For with a mownrwith I use Rome,
and the commons from the earthestly woman,
Which by are mastern'd death.

AUFIDIUS:
Pray you, how
Had we fit of this men's daughter berty to speak.

SLY:
Tranior, Marcius, with a form'd singer have to hear
And elder 'Then how ne'er-body their unblack,
And let myself all then uncles the recomps call'd
'Tis younger by an asn a grotter.

Lamas done him, my mother;
Reating last of that spe
```

---

## Reference Papers

Key papers located in [`wiki/`](./wiki/README.md):

1. **[Attention Is All You Need](./wiki/attention-is-all-you-need.pdf)** (Vaswani et al., 2017)  
   The foundational Transformer architecture introducing Multi-Head Self-Attention.
2. **[Deep Residual Learning for Image Recognition](./wiki/deep-residual-learning-for-image-recognition.pdf)** (He et al., 2015)  
   Introduced residual connections to ease the training of substantially deeper networks.
3. **[Dropout: A Simple Way to Prevent Neural Networks from Overfitting](./wiki/dropout-a-simple-way-to-prevent-neural-networks-from-overfitting.pdf)** (Srivastava et al., 2014)  
   Regularization technique to prevent neural network overfitting.
4. **[Layer Normalization](./wiki/layer-normalization.pdf)** (Ba, Kiros, & Hinton, 2016)  
   Normalization across feature dimensions, critical for stabilizing Transformer training.
