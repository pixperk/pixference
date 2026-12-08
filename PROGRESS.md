# pixference progress

## 2026-12-08

### 1. collected some context

- the first thing is weights. we need to just extract the weights and make it slice readable.
- the id is not the embedding (wte), obviously. you map that through a lookup to see the embedding.
- position (wpe) is just a learned value of the position.
- for the token we add the wte and wpe for that token and its position in the 1024 length sequence that the engine can see at once.
- in gpt-2 a sequence can only be 1024 tokens long.
- if i have say the third token, i'll get full 768 floats for it, and i'll add the positional embedding for that position.
- then after this we write some kernels for the use of our engine, which is the part where we have to optimize and stuff.
- and then comes the forward pass, where first we take these tokens or a single token, embed them, and then pass them through 12 blocks.
- ln is layer norm. it is normalized before attention and then normalized before the mlp, so it is pre-normalized. ln f is the final layer norm, and it is applied before the final result is multiplied with the transpose of wte.
- the result which we get in the last pass, we just multiply it with the transpose of wte. and as we only need the last row, we will not be multiplying it again. we will just take the last row of the result of the last pass and then multiply it with the transpose of wte.
- and then we pass it through the generation pipeline. we pre-fill first and then decode.
- pre-fill runs on all the tokens. like if the user prompted "i have a disease", pre-fill will run on all these tokens and it will give me the logits. we select the last row of that, and this is sampling, and it will be a new token, and i will start running the code from the sampled thing. so for example this new token is "called", so i'll run the code here, and then it will again sample me a new token, say "aids".
- and with every of this, the attention layer, which has qkv, k and v will be calculated and stored in the cache. and the next step, for example if the next step is a decode, it will append the newly calculated k and v for its token to that cache and then use the k and v values from the cache to calculate attention.
- so for every block of the forward pass, we will have a different cache. so for 12 blocks, we'll have 12 different caches.
- can i just put my good redis in here? no, i will not.
- we will do mmap and whatever it takes to make it good.
