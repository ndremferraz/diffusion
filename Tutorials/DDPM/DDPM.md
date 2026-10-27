# Denoising Diffusion Probabilistic Models(DDPM)

When dealing with recent AI advances I usually like reading the original paper and additional resources for illustrations and implementation reference only. 
However, the DDPM paper is filled with complex derivations and explanations that are not straight forward at all. 
So, I just decided to go with [Step-by-Step Diffusion: An Elementary Tutorial](https://arxiv.org/pdf/2406.08929), a lighter tutorial.

## What is the point of Denoising Diffusion Probabilistic Models?
DDPM was an alternative for GANs and VAEs for generative modeling. The term generative modeling in this context is not the same one used to describe LLMs that generate text
by predicting the next token. In generative modeling, we are given multiple sample from some unknown data distribution, e.g. human faces, 
and we want to create a tool that allows to sample from that distribution, i.e. generating realistic human faces. 

## Fundamentals of Gaussian Diffusion
Let's say we have a set of human face 32x32 RGB images, we could hypothetically calculate the mean and variance of each pixel value across the entire dataset and sample each pixel from a Gaussian distribution. In fact, I encourage you to attempt this experiment and you will see that the sampled image does not portrait a realistic image.




