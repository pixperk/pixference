# pixference progress

## now
- working on: weights (read safetensors, match python values)
- next step: step 1, open the weights file and print its size
- decided: mmap, not read. every tensor in the gpt-2 file is misaligned by 3
  bytes, so the f32 slices are `[]align(1) f32`

## log
<!-- one entry per session: date, what got done, what i learned, open questions -->

### 2026-12-08

what i learned:

- the first thing is weights. we just extract the weights and make them slice
  readable.
- the token id is not the embedding. you map the id through a lookup to get the
  embedding.
- position is just a learned value of the position.
- for a token we add the wte and the wpe for that token and its position, in the
  1024 length sequence that the engine can see at once.
- a sequence can only be 1024 tokens long.
- for a token id like 56 i get the full 768 floats for it, and if it is the third
  token in the sentence i add the positional embedding for that position.
- after this we write some kernels for the use of our engine, which is the part
  where we have to optimize and stuff.
- then comes layer 3, where first we take these tokens, or a single token, embed
  them, and then pass them through 12 blocks of the forward pass.
- ln is layer norm. it is normalized before attention and then normalized again
  before the mlp, so it is pre-normalized.
- in a block: normalize, attention, add the residual, normalize, mlp, add the
  residual again.
- the result which we get in the last pass, we multiply with the transpose of
  wte. and as we only need the last row, we will not be multiplying the whole
  thing again. we just take the last row of the result of the last pass and then
  multiply it with our wte.
- prefill runs on all the tokens. the user prompts something, prefill runs on all
  those tokens and gives me the logits. we select the last row of that, sample a
  new token, and then i start running the code again from that sampled token. it
  samples me another new token, and i keep running it.
- with every one of these, the attention layer calculates q, k and v, and the k
  and v get stored in the cache. if the next step is a decode, it uses the k and
  v values from the cache to calculate attention, and it appends the newly
  calculated k and v for its token to that cache.
- for every block of the forward pass we have a different cache. so for 12 blocks
  we have 12 different caches.
