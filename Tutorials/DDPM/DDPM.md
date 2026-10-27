# Denoising Diffusion Probabilistic Models(DDPM)

When dealing with recent AI advances I usually like reading the original paper and additional resources for illustrations and implementation reference only. 
However, the DDPM paper is filled with complex derivations and explanations that are not straight forward at all. 
So, I just decided to go with [Step-by-Step Diffusion: An Elementary Tutorial](https://arxiv.org/pdf/2406.08929), a lighter tutorial.

## What is the point of Denoising Diffusion Probabilistic Models?
DDPM was an alternative for GANs and VAEs for generative modeling. The term generative modeling in this context is not the same one used to describe LLMs that generate text
by predicting the next token. In generative modeling, we are given multiple sample from some unknown data distribution p*(x), e.g. human faces, 
and we want to create a tool that allows to sample from that distribution, i.e. generating realistic human faces. 



