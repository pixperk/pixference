# pixference progress

## 2026-12-08, 12:07 to 02:00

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
- the result which we get in the last pass, we just multiply it with the transpose of wte. and as we only need the last row, we will not be multiplying it again. we will just take the last row of the result of the last pass and then multiply it with the transpose of wte. these are the logits, and we sample this by top k, top p and temperature, or there are many other techniques.
- and then we pass it through the generation pipeline. we pre-fill first and then decode.
- pre-fill runs on all the tokens. like if the user prompted "i have a disease", pre-fill will run on all these tokens, will give me the logits, and then i'll sample those and i'll have the new token. i will start running decode from this new token. so for example this new token is "called", so i'll run decode here, and then it will again sample me a new token, say "aids".
- and with every of this, the attention layer, which has qkv, k and v will be calculated and stored in the cache. and the next step, for example if the next step is a decode, it will append the newly calculated k and v for its token to that cache and then use the k and v values from the cache to calculate attention.
- so for every block of the forward pass, we will have a different cache. so for 12 blocks, we'll have 12 different caches.
- can i just put my good redis in here? no, i will not.
- we will do mmap and whatever it takes to make it good.

### 2. reading the weights file

- i preferred memory mapping because i wanted the data to load in faster.
- the reason to prefer mmap is for two reasons. the vanilla read copies everything, every mb of the page cache into heap, but mmap just "maps" it, and that's why it is faster. mmap does not copy anything, but the kernel has to move the bytes from ssd into the physical page when a page fault occurs. the only difference is that read copies it, but mmap just points to it.
- the other reason is that mmap doesn't load anything. it just maps at the respective pages and loads in only when it is required.

```
warm cache

mmap setup only              0.045 ms
mmap + touch every page     22.653 ms   (33,453 pages of 16 KB)
vanilla read into heap      58.464 ms
```

- when the contents of the page is warm, then on the second run it loads much faster.
- with memory mapping we obviously lose control of when our io happens. but we can take this control back by touching every page once, so that it does not fault when we reach it later, but it takes extra time obviously.
- we have to make sure that the contents of our file do not change. first, we don't get any message if it changes in place. second, we get sigbus if the file is truncated. but as it's a constant file, nothing like this will happen.
- safetensors has no magic number, which i found a bit odd because the earlier databases or the projects which i worked on always had a magic number, but okay, i'll take it.
- the file format of safetensors is: first 8 bytes are header length, then we have the header, which is of that header length, and then we have our actual weights. and this name to offset mapping is in the header.

```
file size            548105171
header length            14283
data buffer size     548090880
```

### 3. parsing the header into a tensor table

- the first one was a problem because the allocator was inside the hash map itself, `std.StringHashMap` stores it, and when it returned the archive, the arena was copied to a different address, but the map would still point to the old address, and that was a problem. so we used the unmanaged one, `std.array_hash_map.String`. because we pass allocators to every put and deinit, there is nothing that can dangle.
- the allocation was leaking, because if the dtype was not legit, the keys were allocated or the keys were already put in map. so we had to take care that if it was not a legit dtype, the orphaned keys in the map get freed, and the keys for which space have been allocated and they are not in map, they also get freed. so these two were handled.
- what surprised me today was, man, zig is actually strict about memory management. you saw when i tripped over that thing, then i had to free the keys and then hoist the key thing so that key could be freed. but i like it. i like the language.
- i really liked walking over the entries in the file and extracting them.
- the data buffer starts at something which would give a remainder of 3 if divided by 4, so our floats are not sitting at the addresses which are divisible by 4. we use that `[]align(1) f32` signature to tell the language please don't assume anything, and produce the machine code accordingly.

```
leaks reported by std.testing.allocator:   4 -> 2 -> 3 -> 0

4   errdefer freed the table but not the keys and shapes inside it
2   key duped inside the put() argument list, before a return in a later argument
3   dupe moved above the __metadata__ skip, and continue does not fire errdefer
0
```

```
tensors            160   (161 keys, one is __metadata__)
tests               19   all mutation checked
data_start       14291   14291 % 4 == 3, so the f32 slices are []align(1) f32
h.0.attn.c_attn.bias    len 2304
  zig       0.48033914          -0.5254326           -0.42926455
  pytorch   0.4803391396999359  -0.5254325866699219  -0.42926454544067383
```

**completed:** mmap loader, safetensors header parsed, 160 tensors in a table,
every value matching pytorch bit for bit. 19 tests.

## 2026-12-09

### 1. the tensor type

- tensors are an important part of how data consisting of multiple dimensions is represented. so for example, if anything has 2 dimensions, then that is a matrix. if 1 dimension, then it's a vector. if 0, then it's a regular number.
- 2 things are very important to visualize this data, and i did it in my vector database as well. one is shape, which is just an array of how many elements there are along each dimension. second is strides, that how much do we need to walk to get down or get right, that means to move one step along a dimension.
- contiguity is when the address locations of the elements we walk are next to each other, and we don't need to jump many address locations to get to the next element.
- for example, in matrix multiplication, if we swap the two inner loops, we can make it faster, so we don't need to jump one whole row to access a column value.

```
C(128,2304) = A(128,768) @ B(768,2304)      452.98 MFLOP
one gpt-2 attention projection, prefill of 128 tokens

k innermost (slow)   156.93 ms    2.89 GFLOP/s
j innermost (fast)    12.00 ms   37.76 GFLOP/s
                                 13x, same answer, same number of multiplies
```
- the tensor doesn't allocate a buffer in toContiguous. when it allocates it's the normal align 4, but tensor data is an `[]align(1) f32` block. so when this allocated block is stored in the tensor struct, it loses the information that it was normally aligned, and assumes it was align 1. so when we try to free it, it panics, because the allocator's record says normally aligned but the type we handed back says align 1.

```
panic: free of        [addr: 109d8c010, len: 48, align: 1]
   mismatches allocation of [addr: 109d8c010, len: 48, align: 4]
```
- something i found surprising: the build does not check generic functions until they are called. i was previously wrong that it is a generic thing. nothing unreferenced compiles, it is not analyzed by zig.
- before doing the forward pass operations, i thought why not first implement simd into matrix multiplication, but i checked it against the assembly and it was already simd-ed. it's because llvm does the magic. it already vectorized my loop and did the operation element wise parallelly. so yeah, i don't need to simd again. and the other things i'll be doing later, which is multi-threading, cache blocking and quantization.

```
the inner loop, compiled ReleaseFast for aarch64

5 x fmul.4s        4-wide f32 multiply
5 x fadd.4s        4-wide f32 add
0 x scalar f32 fma

hand written @Vector(8, f32) against it, same shape, two runs:
  plain loops           13.50 ms / 12.19 ms
  hand @Vector          12.27 ms / 12.43 ms
  they swap places. noise, not a difference.
```

- llvm vectorized it because of the inner loop i chose. every iteration is independent there, and hence the vectorization.

### 2. layernorm

- every row is normalized using its own elements. so what if i had made the typo in the layernorm function and written x.row(0) instead of x.row(i)? the bug which should have come was not there, because the mean and variance of the data were structured so that they produce the same output.
- so there's a learning that while testing you shouldn't use symmetrical data, as bugs can hide.
- the accumulator for the layer norm was f64, so i narrowed it to f32 before the write loop so that we get simd.
- i used biased variance, n, not n-1, just to match pytorch's number.

```
biased    (n)     -0.042635925     matches pytorch
unbiased  (n-1)   -0.042610552     misses, the tolerance is 1e-4
```
- i had tensorf32 return a const slice, because most of the time its data would be read.
- these tensor operations are categorized in 3 categories. one is a normal matrix, where you have rank 2, so column and row. second is that the whole data is treated as one row, like in gelu. and then in layernorm and softmax, we actually normalize it based on the last dimension, and all the data is divided into runs based on that dimension.

**completed:** the tensor type (shape, strides, views, transpose,
materialise), naive matmul at 37 GFLOP/s, embedding, layernorm. 38 tests.

## 2026-12-10

### 1. attention scores

- to calculate actual attention, it is q into k, divided by the square root of the dimension of q or k, which is d divided by the number of heads.
- and how it is made: qkv is one full matrix, we need to cut it into 3 parts. so that's our d, which is row by 3.

$$\text{scores} = \frac{q\,k^\top}{\sqrt{d_h}}, \qquad d_h = \frac{d}{n_\text{heads}}$$

```
qkv (T, 3d). one token's row, gpt-2: d = 768, hd = 64, row = 2304

  [ q: h0 h1 .. h11 ][ k: h0 .. h11 ][ v: h0 .. h11 ]
  0               768              1536            2304
```
- each head runs into all of these 3 parts, q, k and v. so we calculate it by d divided by the number of heads that we want.
- for q base, we calculate it by the index of the current token and then the head which is currently present. similarly the k base, but we skip a d.

```
q    t*row + h*hd              t = asker
k    t2*row + d + h*hd         t2 = askee
out  h*T*T + t*T + t2
```
- the output is one per head, per asking token, per asked token.

```
dst (n_heads, T, T): 12 tables of 3x3, 108 floats

flat    0  1  2 | 3  4  5 | 6  7  8 || 9 10 11 | 12 13 14
h       0  0  0 | 0  0  0 | 0  0  0 || 1  1  1 |  1  1  1
t       0  0  0 | 1  1  1 | 2  2  2 || 0  0  0 |  1  1  1
t2      0  1  2 | 0  1  2 | 0  1  2 || 0  1  2 |  0  1  2
```

```
head 0, 'the cat sat'

stage 5 and 6, masked                 stage 7, after softmax
 -0.618140      -inf      -inf         1.0000  0.0000  0.0000
  1.165057  0.166731      -inf         0.7307  0.2693  0.0000
  0.724966 -0.508540  0.507681         0.4771  0.1390  0.3839
```

```
head 0, token 2's row

without /sqrt(64)    0.8504  0.0000  0.1495
with    /sqrt(64)    0.4771  0.1390  0.3839
```

```
token 'sat', how each head splits its attention

  head     the      cat      sat
    0    0.4771  0.1390  0.3839
    1    0.0002  0.0098  0.9900
    2    0.7822  0.0985  0.1193
    3    0.0212  0.0182  0.9606
    4    0.0625  0.0761  0.8614
    5    0.0211  0.0012  0.9777
    6    0.4894  0.3435  0.1671
    7    0.5533  0.3710  0.0757
    8    0.6217  0.2570  0.1214
    9    0.6596  0.2696  0.0709
   10    0.5885  0.1114  0.3001
   11    0.6719  0.1293  0.1988
```

### 2. the transposed matmul

- we don't need to flip the loops in the transpose multiplication. that's
  because as it is transposed, the required elements are already sitting next
  to each other. so the naive loop will provide us SIMD.

```
matmul    C[i][j] = sum_k A[i][k] * B[k][j]     B walks down a column, stride N
matmulT   C[i][j] = sum_k A[i][k] * B[j][k]     B walks along a row,    stride 1
```

### 3. the causal half of attnOut

- in the attention out function, we don't need to attend to every other token,
  because every other token after the current one will be 0. so no need to dot
  product with 0, as it will be 0.

```
for (0..t + 1) |t2|      not 0..T

T = 1024, per block:   1,048,576 pairs ->  524,800 done
```

### 4. gpt-2 has no output layer

- gpt-2 doesn't have an output layer. we get the final x by layer normalizing
  it with the final layer weights. and then we multiply it with the transpose
  of wte, the same embedding table we started with.

```
x  ->  ln_f  ->  x_final  ->  @ wte^T  ->  logits

the file holds ln_f.weight, ln_f.bias and wte.weight. there is no lm_head.
wte is (50257, 768), so one logit is x_final dotted with that token's own row.
```

**completed:** gelu, addInto, softmax, addBias, scores, attnOut, matmulT,
config.zig. the whole forward pass, twelve blocks, matching pytorch to 7e-6 at
the logits, and the first token predicted: 'the cat sat' -> ' on'. 82 tests.

## 2026-12-11

### 1. argmax jams, the die does not

- the argmax always gives the deterministic answer, and that's why it jams. but
  with the die, we get a weighted answer every time, because we accumulate
  every probability and throw a dart on it like it's a target, and whichever
  takes the biggest area is most likely to come up next. so that's why it
  doesn't jam every time.

```
four possible next words after 'the cat sat', and their probabilities

      ' on'          ' in'      ' down'  ' up'
 |---------------|---------|------|----|
 0              0.50     0.75   0.90   1.0

 r = 0.07  -> ' on'      r = 0.88  -> ' down'
 r = 0.63  -> ' in'      r = 0.94  -> ' up'

 argmax   0.50 means "yes"
 the die  0.50 means "half the time"
```

```
greedy on 'My name is', gpt-2 124M. p is the model's own confidence
in the token argmax just picked

  0  ' John'  0.011      7  ' God'  0.101     14  ' God'  0.279
  1  '.'      0.048      8  '.'     0.434     19  ' man'  0.668
  2  ' I'     0.612     12  ' man'  0.114     20  ' of'   0.909
  5  ' man'   0.016     13  ' of'   0.717     21  ' God'  0.919

step 0 committed to a token the model gave 1.1% to.
' man' went 0.016 -> 0.114 -> 0.668 as the phrase repeated: the loop
feeds itself.
```

### 2. stopping is not the sampler's job

- argmax will stop at some point, which looks very unnatural. so we want to
  pick natural tokens, and for that we can use the weighted probability thing.
  temperature, top-k and top-p have something to do in it, which i don't know
  fully, but as i code i will.
- stopping is a separate rule, which a sampler can't do.
- end of text is a token like any other. argmax has deterministic token
  choosing, so end of text almost never comes up. with a sampler it just might.

```
greedy, 'I am a boy', 40 tokens

'I am a boy, and I am a girl. I am a boy, and I am a girl. I am a
 boy, and I am a girl. I am a boy, and I am a girl.'

highest p(<|endoftext|>) over those 40 steps:  0.002470

never the argmax, not once. so greedy cannot emit the stop token at
all, and the only thing that ends the text is the budget running out.
a dart hits 0.00247 about once in 400 throws.
```

```
vocab_size 50257, ids 0..50256.  <|endoftext|> is 50256, the last one.
nothing in the maths treats it differently: it gets a logit, a softmax
probability and a segment of the ruler like every other token.

stop if  T == max_T        the budget. the only one that fires today
stop if  next == 50256     <|endoftext|>, the model saying it is done
```

### 3. temperature

- temperature decides how random the next token would be. for example, if the
  temperature is 0, we just do argmax. argmax has a deterministic answer for
  what the next token would be, because it picks the one which has the highest
  value.

$$p_i = \frac{e^{\ell_i/\tau}}{\sum_j e^{\ell_j/\tau}}$$

the divide lands on the logits, before the exponential. dividing the
probabilities instead does nothing at all, because the tau cancels:

$$\frac{p_i/\tau}{\sum_j p_j/\tau} = \frac{p_i}{\sum_j p_j} = p_i$$

```
gpt-2's real logits after 'the cat sat', softmaxed at each tau

  tau     ' on'     ' in'   ' down'  ' there'     ' up'      tail
  0.1    0.9988    0.0012    0.0000    0.0000    0.0000    0.0000
  0.5    0.6665    0.1743    0.0626    0.0291    0.0188    0.0487
  1.0    0.2599    0.1329    0.0797    0.0543    0.0437    0.4295
  2.0    0.0195    0.0140    0.0108    0.0089    0.0080    0.9387
  5.0    0.0005    0.0004    0.0004    0.0004    0.0003    0.9980

tau -> 0 is argmax, tau -> infinity is uniform over all 50257. so the
greedy branch is the limit, not a special case bolted on the side.
```

```
same prompt, same engine, 32 tokens, seed 42

greedy    the cat sat on the floor, and the cat was sitting on the floor.
          "I'm not sure what happened, but I think it was a cat that was

tau 1.0   the cat sat firmly on his haunches as the terrified 'disturbances'
          of the imagination had thawed at the encounter soaks into the
          simple smileys by the nurse
```

```
three ways to test a function that answers differently every call

  degenerate   one token holds all the mass, so only one answer is possible
  fixed seed   same seed replays exactly. catches regressions, not shapes
  statistical  40,000 draws, check the counts against the probabilities

9 mutations, 7 caught. the statistical tests caught the broken cdf, both
temperature bugs and the value-receiver copy. no fixed-seed test could
have caught any of those: a wrong sampler still replays consistently.
```

**completed:** argmax, the generation loop, last-row-only logits (13.3s to
4.5s for 32 tokens), eos from config, and sampler.zig: xoshiro, the cdf walk,
temperature, and greedy as the tau=0 limit. 32 greedy tokens identical to
pytorch. 98 tests.

## 2026-12-12

### 1. why temperature is not enough

- temperature is a dial for how random the next token would be. there can be
  two situations: one where one of the tokens has a legitimately higher
  probability, and one where the probabilities are almost equal. we would want
  to keep temperature low in the first and not in the second.
- but we can't have different temperatures for different scenarios, because we
  do not know in advance.
- so we use top-k for picking the top probabilities, and top-p for picking the
  probabilities that sum to a certain probability.

```
five candidates, two moments

A. the model is sure        0.95  0.02  0.01  0.01  0.01
B. the model has no idea    0.21  0.20  0.20  0.20  0.19

temperature rescales both the same way, so there is no value that is
right for both: low enough for B jams A, high enough for A ruins B.

top-k = 2    A: 0.95 0.02 | rest        right one kept, junk gone
             B: 0.21 0.20 | rest        threw away three fine options

top-p = 0.9  A: 0.95 | rest             one token covers 95%, keeps 1
             B: 0.21 0.20 0.20 0.20 |   needs four to reach 90%, keeps 4
```

```
how many tokens it takes to reach 90% of the belief, gpt-2 124M

prompt                              top1   k for p=0.9   top token
'The capital of France is Par'     0.748            10   'c'
'the cat sat'                      0.260            76   ' on'
'2 + 2 ='                          0.102          1171   ' 3'
'My name is'                       0.011          2952   ' John'
'I think the best thing about'     0.193          3831   ' this'

10 against 3831, a 380x range, in the same model a few tokens apart.
```

```
how you know at sample time: sort, then add. the running total is the
measurement. first 8 tokens of each

'The capital of France is Par'           'My name is'
  0 'c'       0.7483   0.7483              0 ' John'    0.0106   0.0106
  1 'ac'      0.0580   0.8063              1 ' James'   0.0084   0.0190
  2 'e'       0.0306   0.8370              2 ' David'   0.0079   0.0270
  3 'is'      0.0155   0.8525              3 ' Michael' 0.0072   0.0342
  7 'iser'    0.0066   0.8909              7 ' a'       0.0051   0.0556

after the same eight tokens, one is at 89% and the other at 5.6%.
nothing has to detect "is this confident". the sum says so.
```

```
temperature  one number, chosen before the run, applied all 32 steps
top-k/top-p  a rule that reads the 50257 numbers in front of it, each step

they stack, they do not replace:

logits -> /tau -> softmax -> top-k cut -> top-p cut -> renormalise -> dart
```

### 2. the cutoff, and why it is free

- we can optimise the sampling by a lot. first, we select n0 elements, not the
  complete thing. there is a proof that no element smaller than the cutoff
  probability can be in the nucleus, that is the top-p. so we put all the
  elements above the cutoff in and calculate that much, and then we always take
  our probability slice till there: we don't sort the whole thing, and in every
  loop we only go till that element.
- this doesn't affect the output. only top-k and top-p do, and why is the point
  above.

$$\text{cutoff} = \frac{1-p}{n-1}$$

suppose a token with probability q is in the nucleus. everything above it is
in too, and the walk was still under p when it reached q. the tokens after q
number at most n-1 and are each at most q, so:

$$\text{mass outside} \le (n-1)\,q < (n-1)\cdot\frac{1-p}{n-1} = 1-p$$

less than 1-p outside means more than p was already inside before q, so the
walk had stopped. q was never added. in words: for a tiny token to matter,
everything below it has to be tiny too, and then they cannot add up to the 1-p
the nucleus is allowed to leave out.

```
gpt-2, p = 0.9, n = 50257:  cutoff = 0.1 / 50256 = 1.99e-6

how many clear it, so how many get sorted:

  'The capital of France is Par'      1,203 of 50,257    42x less
  'My name is'                       11,920 of 50,257     4x less
  'I think the best thing about'     16,511 of 50,257     3x less

a bound, not an estimate: it never drops a token that would have been
kept, in any distribution. so the text is identical with or without it.
```

```
the three cuts, and only two of them are cuts

  cutoff   speed only. the answer is identical with or without it
  top-k    a real cut, by count. never more than k candidates
  top-p    a real cut, by mass. as many as it takes to reach p
```

### 3. generalising scores for the kv cache

- where we were passing scores the qkv matrix, now we pass it q and k tensors
  separately. for the prefill phase we give queries for the whole table, that
  means every token to every other token, but for decode only the current token
  to every other token. so q will be shape[0] = 1 on decode.
- that is calculated by the offset, which is n_kv minus n_q. in the prefill
  phase n_kv and n_q are the same, say 3 and 3, so the offset is 0.
- the position is the offset plus the token number, and everything after that
  position becomes minus infinity.

```
scores(qkv, n_heads, dst)        ->  scores(q, k, n_heads, dst)
       (T, 3d)                            (n_q, d)  (n_kv, d)

one tensor has one row count, and it was doing two jobs: how many ask,
and how many can be asked. in decode those differ, so the input splits.
```

```
   prefill n_q=3 n_kv=3            decode n_q=1 n_kv=4
        k0 k1 k2                        k0 k1 k2 k3
   q0 [  *  -  - ]                 q3 [  *  *  *  * ]
   q1 [  *  *  - ]
   q2 [  *  *  * ]                 the same bottom row, computed alone

rows 0..2 were finished in earlier steps and cannot change.
```

```
offset = n_kv - n_q = (already cached) + (new) - (new) = already cached
pos    = offset + t

  prefill  n_kv=3 n_q=3  offset=0   pos = t      row i is token i
  decode   n_kv=4 n_q=1  offset=3   pos = 3      the one row is token 3

t is which row of the output. pos is which token that row actually is.
they were the same number until the cache arrived.
```

```
d=4, one head. every value the loop sees

  prefill offset=0                  decode offset=3
  t  pos  t2  t2>pos  dst           t  pos  t2  t2>pos  dst
  0   0    0    no     0            0   3    0    no     0
  0   0    1   YES    1 -inf        0   3    1    no     1
  0   0    2   YES    2 -inf        0   3    2    no     2
  1   1    0    no     3            0   3    3    no     3
  1   1    1    no     4
  1   1    2   YES    5 -inf        four slots, none masked: token 3
  2   2    0    no     6            may see everything including itself
  2   2    1    no     7
  2   2    2    no     8
```

```
what the function stopped doing

  gone     row % 3, d = row / 3        no fused thirds
  gone     + d to reach the k base     k has its own tensor
  changed  t*row -> t*d                the stride is d, not 3d
  changed  T, T -> n_q, n_kv
  changed  t2 > t -> t2 > offset + t

old   q: t*2304 + h*64     k: t2*2304 + 768 + h*64
new   q: t*768  + h*64     k: t2*768  + h*64
```

```
n_q < n_kv is what makes it decode, not n_q == 1

  n_q=3 n_kv=3     prefill
  n_q=1 n_kv=1     also prefill, a one token prompt
  n_q=1 n_kv=4     decode
  n_q=8 n_kv=100   speculative decoding, 8 drafts verified in one pass

so scores never has to know which mode it is in, and step 9 needs no
new kernel.
```

### 4. pos, and the kv cache landing

- pos is what we see after the current prompt length, so the query is the
  current row only for decode.

```
the invariant: ids[n] is at position n

prefill   forward(ids[0..prompt_len], 0)      n_q = prompt_len, n_kv = same
decode    forward(ids[n .. n+1], n)           n_q = 1, n_kv = n+1

pos appears in exactly four places:
  the signature
  score_buf and probs_buf, the only two sized by both counts
  the cache write, at (pos + t) * d
  embed, which needs wpe.row(pos + i) or every token thinks it is the first
```

```
q is only the new rows, k and v are all of them. that asymmetry is the cache

  q  (n_q,  d)   from q_pool, scratch, thrown away each layer
  k  (n_kv, d)   from k_pool[l*max_T*d ..], kept
  v  (n_kv, d)   from v_pool[l*max_T*d ..], kept
```

```
128 greedy tokens, same prompt, same ids out

              before      after     speedup
   32 tokens   4.169s     0.798s      5.2x
   64 tokens  15.058s     1.509s     10.0x
  128 tokens  58.938s     2.897s     20.3x

  ms per token   130 -> 461      25.0 -> 22.6

the per token cost stops climbing, and falls, because the 1.2s of mmap
amortises. the speedup grows with length: an O(n^2) term was removed,
not reduced.
```

**completed:** model.zig, which took the forward pass out of main (350 lines to
187): Block, Model and State, with state passed in rather than owned so two
sequences can share one mapping. scores and attnOut generalised to take q, k
and v separately, masked by n_kv - n_q. embed given a pos. then the cache
itself: k_pool and v_pool, prefill once and decode one token at a time. 128
greedy tokens went 58.9s to 2.9s, 44 tokens/second, with the ids still
identical to pytorch. 111 tests.

## 2026-12-13

### 1. was my machine using its resources nicely?

to read everything in memory, was my machine taking or using its resources
nicely? it was not. when i ran parallel accumulators i found that more data
could be read in a second, and that meant i had not reached the memory
roofline yet.

```
548.1 MB of weights, summed, no matmul in the way

                   ms      GB/s
  warm x1        64.2       8.5
  warm x16        6.7      81.8
```

```
sweeping the number of accumulators

  accs     GB/s
     1      8.4
     2     15.8     each doubling doubles the speed
     4     30.8
     8     56.9
    10     64.8
    16     79.8     plateau
    32     80.0
```

```
495 MB read per decode token

  memory roof     6.0 ms/token    165 tok/s
  pixference     21.3 ms/token     46.9 tok/s
  on the table         3.5x
```

### 2. it was never about simd

it's not about simd, it's about llvm. it was packing the scalars held in my
accumulators into vector lanes and then unpacking them again. llvm was
shuffling in and out, and that is why i will use @Vector.

```
--prof, 63 decode steps, before anything was changed

  stage                   ms      share     calls     us/call
  logits              924.27    68.98%        63    14670.94
  fc                  135.05    10.08%       756      178.64
  mlp_proj            127.26     9.50%       756      168.33
  qkv                  83.34     6.22%       756      110.23
  attn_proj            33.27     2.48%       756       44.01
  gelu                 18.13     1.35%       756       23.98
  everything else under 0.4% each
  total              1339.97          = 21.27 ms/token
```

```
all the versions of matmulT, at the unembedding
(1,768) @ (50257,768)^T, 154.4 mb read per token

                            us/call     GB/s
  one accumulator             14671      10.5
  16 scalar accumulators       5843      26.4
  @Vector(4) x 4             ~2000      ~77     not in the engine yet,
                                                measured on the same shape

matmul, for comparison, already vectorized by llvm since 12-09

  qkv          64.2 GB/s
  mlp_proj     56.1
  attn_proj    53.6
  fc           52.8
  the roof     80
```

```
the hot loop, instructions that only move values between lanes

                     scalar [16]f32    @Vector(4) x4
  mov.s                           9                0
  ld1.s                           4                0
  ext.16b                         2                0

same loads, same arithmetic, same answer to 5 digits
40.9 GB/s -> 76.7 GB/s
```

```
16 accumulators landed, ids still identical to pytorch

   max-new     before        now     tok/s    speedup
        32     4.169s     0.459s      69.7       9.1x
        64    15.058s     0.845s      75.8      17.8x
       128    58.938s     1.667s      76.8      35.3x

46.9 -> 76.8 tok/s, and 21.27 -> 12.27 ms/token
```

### 3. the vector version

now when we use vectors, llvm does not have to run extra instructions to pack
in and out, which is what the hot loop was doing when i used the simple
accumulator loop.

```
all three versions of matmulT in the engine
(1,768) @ (50257,768)^T, 154.4 mb read, 63 decode steps

                           us/call     GB/s    share of decode
  one accumulator            14671     10.5         68.98%
  16 scalar accumulators      5843     26.4         46.55%
  @Vector(4) x 4              2132     73.0         24.68%

10.5 -> 26.4 -> 73.0 GB/s, and the roof is 80
```

```
--prof after the vector version, 63 decode steps

  stage                   ms      share     calls     us/call
  logits              134.32    24.68%        63     2132.11
  fc                  133.56    24.55%       756      176.67
  mlp_proj            125.75    23.11%       756      166.34
  qkv                  82.04    15.08%       756      108.52
  attn_proj            33.05     6.07%       756       43.71
  gelu                 18.07     3.32%       756       23.90
  embed                 4.60     0.85%        63       73.01
  scores                4.20     0.77%       756        5.56
  attn_out              3.38     0.62%       756        4.47
  split                 1.34     0.25%       756        1.77
  softmax               1.20     0.22%       756        1.58
  ln_1                  0.80     0.15%       756        1.06
  ln_2                  0.77     0.14%       756        1.02
  fc_bias               0.33     0.06%       756        0.44
  qkv_bias              0.26     0.05%       756        0.35
  attn_proj_bias        0.17     0.03%       756        0.23
  mlp_proj_bias         0.14     0.03%       756        0.18
  ln_f                  0.06     0.01%        63        0.96
  resid_2               0.05     0.01%       756        0.07
  resid_1               0.05     0.01%       756        0.07
  total               544.16          = 8.64 ms/token

logits is no longer the biggest line. fc is
```

```
the four matmul calls, which llvm vectorized on its own back on 12-09

                us/call      MB     GB/s
  qkv            108.52     7.08     65.0
  mlp_proj       166.34     9.44     56.5
  attn_proj       43.71     2.36     53.7
  fc             176.67     9.44     53.0
  the roof                           80
```

```
128 greedy tokens, same prompt, ids identical to pytorch at every stage

                        seconds   ms/token    tok/s
  before the cache       58.938      460.5      2.2
  kv cache                2.732       21.3     46.9
  16 scalar accumulators  1.667       13.0     76.8
  @Vector(4) x 4          1.212        9.5    105.6

  48.6x on the day, from 2.2 to 105.6 tokens a second
```

```
495 mb read per decode token, roof 80 GB/s

  the floor      6.0 ms/token    165 tok/s
  pixference     9.5 ms/token    105.6 tok/s
  left on it          1.6x
```

### 4. how a worker works in the thread pool

more optimization can be achieved by running the matrix multiplication on
different threads.

gen is the latest job which was handed out.

main hands out the worker a job. if the worker has completed the last job and
the stop signal has not come, it keeps spinning. if either of those has
happened, that is, either the stop has come or a new job has come, it exits
out of the loop which keeps it spinning, and then exits if the stop signal has
come, and if the stop has still not come, it just claims the new job.

we could have used a channel as well, the select type stuff which Go uses:
select either on the signal of stop, or on the signal of whether gen has
changed. in zig we do not have selects, but we have a queue which has close as
a stop signal, so we could have used that as select. but we do not use it
because a channel sleeps and the kernel has to wake the thread which is parked
on the channel, and that round trip costs more time than spinning costs.

it is not that if we use more threads then we will have more parallelism. if we
grow the number of threads, they all share only one memory controller, and this
will plateau the performance or bring it back down.

```
why the threads are spawned once, 200 rounds of spawn plus join, empty body

   threads        us per round
         1                41.1
         2                36.0
         4                62.2
         5                75.0
         8               120.7

  49 matmul calls per token x 75 us = 3.7 ms of a 9.7 ms token
```

```
waking three workers and waiting for all three, 20000 rounds

                     us per round   ms per token   of 9.7 ms   of 1.3 ms
  std.Io.Queue             11.943          0.585        6.0%         45%
  gen/done spin             0.260          0.013       0.13%        1.0%
```

```
matmulT split by output column. 154.4 MB a call, once a token

                  us/call     GB/s   share of decode
  1 thread           2172     71.1            24.52%
  3 threads          1048    147.3            13.37%
  the 3 thread roof            172
```

```
128 greedy tokens, best of three, 32/32 identical at every count

   threads   ms/token    tok/s
         1       9.51    105.2
         2       8.90    112.3
         3       8.75    114.3   peak
         4       8.79    113.7
         6       9.10    109.9
         8       9.46    105.7   back to serial
```

```
1 GB summed, 16 vector chains a thread. the share is what plateaus

   threads   total GB/s   per thread
         1         77.2         77.2
         3        171.9         57.3
         8        214.1         26.8
        15        227.1         15.1
```

```
the spin tax: what adding workers does to the kernels that are not threaded

   threads   logits us    fc us   mlp_proj us   qkv us
         1     2372.88   195.98        184.25   123.44
         3     1131.29   198.60        186.75   122.81
         8      795.75   223.55        216.28   132.38
        12      755.29   234.34        226.97   137.59

  3 to 12 threads: logits saves 0.38 ms, everything else loses 1.09 ms
```

```
48x became 52x

                            ms/token    tok/s
  no cache, scalar             460.5      2.2
  kv cache                      21.3     46.9
  16 scalar accumulators        13.0     76.8
  @Vector(4) x 4                 9.51    105.2
  matmulT on 3 threads           8.75    114.3

  the roof, one core             6.0      165      at 71%
  the roof, three threads        2.88     347      at 33%
```

## 2026-12-14

### 1. splitting k instead of j

$$dst_j = \sum_{k=0}^{K-1} a_k B_{kj}$$

i tried the j-split first, but obviously it failed, because to compute one
single column it needs to visit every row. all rows have to be visited in every
worker, and no amount of splitting would have saved that. but in the k-split we
are dividing the contiguous address locations between the workers, and that is
why it is more efficient, much more efficient.

we will keep the j-split for prefill, not because it is better than the faster
k-split, but because the faster k-split requires too much memory for prefill, as
it does not just have one row.

```
one thread, no pool, mlp_proj K=3072 N=768. the slice a single worker owns

  what                   us    useful MB     GB/s
  j slice 1 of 1     136.64         9.44     69.1
  k slice 1 of 1     134.19         9.44     70.3
  j slice 1 of 2     285.88         4.72     16.5
  k slice 1 of 2      65.19         4.72     72.4
  j slice 1 of 4     284.97         2.36      8.3
  k slice 1 of 4      31.86         2.36     74.1
  j slice 1 of 12    145.59         0.79      5.4
  k slice 1 of 12     10.74         0.79     73.2

  one thread doing a twelfth of the columns takes as long as doing all of them
```

```
the same effect with no matmul in it, pure reads over one 9.44 MB buffer

  what                                      us    useful MB     GB/s
  first 3072 B of every 3072 B row      109.96         9.44     85.8
  first 1536 B of every 3072 B row      221.01         4.72     21.4
  first  768 B of every 3072 B row      130.53         2.36     18.1
  first  256 B of every 3072 B row      101.61         0.79      7.7
  contiguous     9.44 MB                110.68         9.44     85.3
  contiguous     0.79 MB                  8.87         0.79     88.6

  touching a row costs the row: 101.61 us for 0.79 MB strided,
  8.87 us for the same 0.79 MB laid out next to itself
```

```
the k-split landing, --threads sweep, best of 5 at 128 tokens

   threads   ms/token    tok/s
         1       9.66    103.5
         2       7.08    141.3
         3       5.46    183.1
         4       5.57    179.5
         6       5.72    174.8
         8       5.22    191.5
        10       4.74    210.9
        12       4.58    218.2
        15       5.84    171.3
```

```
52x became 100x

                            ms/token    tok/s
  no cache, scalar             460.5      2.2
  kv cache                      21.3     46.9
  16 scalar accumulators        13.0     76.8
  @Vector(4) x 4                 9.51   105.2
  matmulT on 3 threads           8.75   114.3
  matmul on 12 threads, j        7.78   128.5
  matmul on 12 threads, k        4.58   218.2

  the roof, twelve threads       2.25     444      at 49%
```

```
where decode goes now, 12 threads. the four matmuls were 80%, now 59.6%

  stage          us/call     GB/s    share
  mlp_proj         67.14      141   21.02%
  logits          682.89      226   17.82%
  fc               56.81      166   17.79%
  qkv              45.38      156   14.21%
  gelu             28.60      0.9    8.96%
  attn_proj        20.93      113    6.55%

  logits is finished: 226 GB/s against a 227 GB/s roof
  gelu is not a memory problem, it is 3072 scalar tanh calls
```

### 2. gelu through exp instead of tanh

$$\text{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\tfrac{2}{\pi}}\left(x + 0.044715x^{3}\right)\right)\right) = x\,\sigma\!\left(\sqrt{\tfrac{8}{\pi}}\left(x + 0.044715x^{3}\right)\right)$$

i tried to optimize the arithmetic by factorizing and using the sigmoid form,
but it did not help much. and the tanh was slow because libm does a full range
reduction and our bounded activation never needs this.

```
3072 elements, the transcendental on its own, outside the engine

  what                          us/call    ns/elem   max abs err
  std.math.tanh                   11.59       3.77    0.00000000
  1 - 2/(exp(2v)+1)                3.02       0.98    0.00000018
  2/(1+exp(-2v)) - 1               3.26       1.06    0.00000018
  same with @exp2                  3.06       1.00    0.00000018
  same in @Vector(8)               3.31       1.08    0.00000018
  pade, no exp, clamped            0.38       0.12    0.02352029

  @Vector buys nothing: llvm already vectorises the scalar loop
  pade is 8x faster again and 200x over the 1e-4 tolerance, so it is out
```

```
gelu in the engine, --prof, us/call

   threads   before    after
         1       --    17.02
        12    28.60    19.68

  the whole kernel standalone, same 3072 floats:  4.77 us
```

```
measured and eliminated as the reason for 4.77 standalone vs 17.02 in the engine

  the libm call blocking vectorisation     no: removing it left 17.02
  slices that cannot be proven non-aliasing no: within noise
  align(1) on Tensor.data                   no: within noise
  input range, +/- 2 to +/- 120             no: no trend
  cold source or destination buffers        no: within noise, in place is not faster
  the spin tax from 11 spinning workers     no: 17.02 at one thread
```

compiler_rt is zig's runtime library, and the exponential it ships is slow.
that is why i spent the whole evening chasing where the time was going. i
could not use apple's expf either. i tried every way i could find and all of
them failed. so i wrote my own expVec.

```
reaching apple's expf from the engine, every attempt failed

  noinline on the wrapper        21.37 / 18.63 us, no change
  link_libc on the exe module    no change
  link_libc on the engine too    no change
  extern "c" fn expf             binds the local symbol anyway
```

### 3. writing the exponential

$$e^{x} = 2^{x\log_{2}e} = 2^{n}\cdot 2^{f}, \qquad n = \operatorname{round}(x\log_{2}e),\quad f = x\log_{2}e - n$$

calculating e to the power x is difficult in f32 because the terms blow up
before they shrink. that is why we need to split it, and this function does
exactly that. it is all because of the taylor series: the proof says it
converges, but for f32 it is a bit difficult to not blow up. and that is why we
split it into two parts and do this.

```
why the series alone cannot be used, at x = -20, summing 60 terms

  largest term seen   4.3100e+07
  the answer          2.0612e-09
  ratio               2.091e+16     f32 holds about 7 digits
```

```
the three versions of gelu, us/call at 12 threads

  std.math.tanh                 28.60
  @exp, scalar                  19.68
  expVec, 4 wide                 1.42

  13.8x = about 4x from simd, which the opaque call had been blocking,
          times about 3.5x from not calling compiler_rt's expf at all
```

```
zig build binaries resolve @exp to compiler_rt, not to the system libm

  Apple's expf                   1.65 ns   every zig build-exe binary
  compiler_rt.exp.expf          ~6.4  ns   every zig build binary, including ours

  identical gelu machine code in both, 317 instructions, five bl _expf.
  link_libc on either module does not change it: the static symbol wins.
```

```
expVec accuracy, 11700 points over -80..80

  worst relative error    1.82e-7     1.5 ulp
  f32 epsilon             1.19e-7
  worst |b| after reduction  0.346568  bound ln2/2 = 0.346574
```

```
104x, and the four matmuls are now 84.8% of decode

                            ms/token    tok/s
  no cache, scalar             460.5      2.2
  kv cache                      21.3     46.9
  16 scalar accumulators        13.0     76.8
  @Vector(4) x 4                 9.51   105.2
  matmulT on 3 threads           8.75   114.3
  matmul on 12 threads, j        7.78   128.5
  matmul on 12 threads, k        4.58   218.2
  gelu through expVec            4.36   229.4

  the roof, twelve threads       2.11    473      at 48.4%

  229.4 is the median of 9 runs, range 209.7 to 234.8
```

### 4. every version of the two kernels

for matmulT: the 16 accumulators only got a third of the way, because they were
scalars and LLVM had to pack them into vectors and unpack them again, and those
extra instructions were on the hot path.

the first one, 884d626:

```zig
pub fn matmulT(a: Tensor, b: Tensor, dst: []f32) TensorError!Tensor { // a @ b^T
    if (a.rank != 2 or b.rank != 2) return TensorError.NotAMatrix;
    if (!a.isContiguous() or !b.isContiguous()) return TensorError.NotContiguous;
    // the one guard matmul does differently: k is b's columns, not its rows
    if (a.shape[1] != b.shape[1]) return TensorError.InnerDimensionMismatch;
    if (dst.len != a.shape[0] * b.shape[0]) return TensorError.ShapeMismatch;

    const M = a.shape[0];
    const N = b.shape[0];
    const K = a.shape[1];

    for (0..M) |i| {
        const a_off = i * K;
        for (0..N) |j| {
            const b_off = j * K;
            var sum: f32 = 0;
            // both rows walk stride 1, so this is a dot product, no ikj flip
            for (0..K) |k| sum += a.data[a_off + k] * b.data[b_off + k];
            dst[i * N + j] = sum;
        }
    }

    return Tensor.init(dst, &.{ M, N });
}
```

the 16 scalar accumulators were never committed. they lived in a scratchpad long
enough to be measured and then the @Vector version replaced them, so the only
record of that step is the numbers below.

the @Vector one, 3d1cce9:

```zig
pub fn matmulT(a: Tensor, b: Tensor, dst: []f32) TensorError!Tensor { // a @ b^T
    if (a.rank != 2 or b.rank != 2) return TensorError.NotAMatrix;
    if (!a.isContiguous() or !b.isContiguous()) return TensorError.NotContiguous;
    // the one guard matmul does differently: k is b's columns, not its rows
    if (a.shape[1] != b.shape[1]) return TensorError.InnerDimensionMismatch;
    if (dst.len != a.shape[0] * b.shape[0]) return TensorError.ShapeMismatch;

    const M = a.shape[0];
    const N = b.shape[0];
    const K = a.shape[1];

    for (0..M) |i| {
        const a_off = i * K;
        for (0..N) |j| {
            const b_off = j * K;
            var acc: [4]V = @splat(@splat(0));
            var k: usize = 0;

            // both rows walk stride 1, so this is a dot product, no ikj flip
            while (k + 16 <= K) : (k += 16) {
                inline for (0..4) |g| {
                    const av = @as(*align(1) const V, @ptrCast(a.data.ptr + a_off + k + g * 4)).*;
                    const bv = @as(*align(1) const V, @ptrCast(b.data.ptr + b_off + k + g * 4)).*;
                    acc[g] += av * bv;
                }
            }
            var v: V = @splat(0);
            for (acc) |x| v += x;
            var sum = @reduce(.Add, v);
            while (k < K) : (k += 1) sum += a.data[a_off + k] * b.data[b_off + k];
            dst[i * N + j] = sum;
        }
    }

    return Tensor.init(dst, &.{ M, N });
}
```

and today, split by column across the pool. the guards moved up into matmulT and
matmulTPool, leaving the body as a slice one worker owns:

```zig
fn matmulTSlice(a: Tensor, b: Tensor, dst: []f32, thread_id: usize, n: usize) void {
    const M = a.shape[0];
    const N = b.shape[0];
    const K = a.shape[1];

    for (0..M) |i| {
        const a_off = i * K;
        // (t+1)N/n is also worker t+1's j0, so the strips tile [0,N) with no gap
        const j0 = thread_id * N / n;
        const j1 = (thread_id + 1) * N / n;
        for (j0..j1) |j| {
            const b_off = j * K;
            var acc: [4]V = @splat(@splat(0));
            var k: usize = 0;

            // both rows walk stride 1, so this is a dot product, no ikj flip
            while (k + 16 <= K) : (k += 16) {
                inline for (0..4) |g| {
                    const av = @as(*align(1) const V, @ptrCast(a.data.ptr + a_off + k + g * 4)).*;
                    const bv = @as(*align(1) const V, @ptrCast(b.data.ptr + b_off + k + g * 4)).*;
                    acc[g] += av * bv;
                }
            }
            var v: V = @splat(0);
            for (acc) |x| v += x;
            var sum = @reduce(.Add, v);
            while (k < K) : (k += 1) sum += a.data[a_off + k] * b.data[b_off + k];
            dst[i * N + j] = sum;
        }
    }
}
```

```
matmulT, (1,768) @ (50257,768)^T, 154.4 MB a token

  version                     us/call    GB/s   % of roof   share of decode
  one accumulator               14671    10.5         13%            68.98%
  16 scalar accumulators         5843    26.4         33%            46.55%
  4 x @Vector(4, f32)            2132    73.0         91%            24.68%
  split by column, 3 threads     1048   147.3         86%            13.37%
  12 threads                      689   226.1         97%            19.68%

  the % of roof column moves because the roof moves: 80 GB/s on one core,
  172 on three, 234 on twelve
```

```
the lane shuffling that [16]f32 cost, instructions per iteration

  instruction    [16]f32    4 x @Vector(4, f32)
  mov.s                9                      0
  ld1.s                4                      0
  ext.16b              2                      0
```

for gelu: first the tanh, and then why did we move on to another version?
because std.math.tanh is zig's own general purpose tanh, it does the full range
in four branches, and it is an opaque call and it is slow.

the first one, d2632b7:

```zig
pub fn gelu(x: Tensor, dst: []f32) TensorError!Tensor {
    if (!x.isContiguous()) return TensorError.NotContiguous;
    if (dst.len != x.numel()) return TensorError.ShapeMismatch;

    const sqrt_two_by_pi: f32 = @sqrt(2.0 / std.math.pi);
    for (x.data, 0..) |v, i| {
        const inner_term = v + 0.044715 * v * v * v;
        const temp = sqrt_two_by_pi * inner_term;
        const tanh = std.math.tanh(temp);
        const res = 0.5 * v * (1 + tanh);
        dst[i] = res;
    }

    return Tensor.init(dst, x.shape[0..x.rank]);
}
```

the sigmoid rewrite, 2420a76. exact algebra, and the 0.5 and the 1+ both vanish:

```zig
pub fn gelu(x: Tensor, dst: []f32) TensorError!Tensor {
    if (!x.isContiguous()) return TensorError.NotContiguous;
    if (dst.len != x.numel()) return TensorError.ShapeMismatch;

    // gpt-2's tanh form rewritten as x*sigmoid(2y), not the gelu_quick approximation
    const sqrt_eight_by_pi: f32 = @sqrt(8.0 / std.math.pi);
    for (x.data, 0..) |v, i| {
        const inner_term = v * (1 + 0.044715 * v * v);
        const z = sqrt_eight_by_pi * inner_term;
        dst[i] = v / (1 + @exp(-z));
    }

    return Tensor.init(dst, x.shape[0..x.rank]);
}
```

and today, d204478, four at a time through an exp with no call in it:

```zig
pub fn gelu(x: Tensor, dst: []f32) TensorError!Tensor {
    if (!x.isContiguous()) return TensorError.NotContiguous;
    if (dst.len != x.numel()) return TensorError.ShapeMismatch;

    // gpt-2's tanh form as x*sigmoid(2y), not gelu_quick. @exp is a call, expVec is not
    const k: f32 = @sqrt(8.0 / std.math.pi);
    const c: V = @splat(k);
    const coef: V = @splat(0.044715);
    const one: V = @splat(1);

    var i: usize = 0;
    while (i + 4 <= x.data.len) : (i += 4) {
        // align(1) because Tensor.data also describes the mmap, which starts at byte 14291
        const v = @as(*align(1) const V, @ptrCast(x.data.ptr + i)).*;
        const z = c * (v * (one + coef * v * v));
        dst[i..][0..4].* = v / (one + expVec(-z));
    }
    // the tail wastes three lanes rather than keeping a second copy of the maths
    while (i < x.data.len) : (i += 1) {
        const v = x.data[i];
        const z = k * v * (1 + 0.044715 * v * v);
        dst[i] = v / (1 + expVec(@splat(-z))[0]);
    }

    return Tensor.init(dst, x.shape[0..x.rank]);
}
```

```zig
// e^x = 2^(x*log2e) = 2^n * 2^f, n an integer and f in [-1/2, 1/2]
fn expVec(input: V) V {
    // the bit trick has no overflow check: past 80 the exponent field carries into the sign
    const v = std.math.clamp(input, @as(V, @splat(-80)), @as(V, @splat(80)));
    const log2e = @as(V, @splat(0x1.715476p+0));
    // 1.5*2^23, where an f32's ulp is exactly 1, so adding rounds to the nearest integer
    const magic_number = @as(V, @splat(0x1.8p23));

    // one add does the rounding: z carries n in its low mantissa bits
    const z = @mulAdd(V, v, log2e, magic_number);
    const n = z - magic_number;

    // ln2 in two pieces: hi's low 8 mantissa bits are zero, so n*hi is exact
    const ln2_hi = @as(V, @splat(0x1.62e4p-1));
    const ln2_lo = @as(V, @splat(0x1.7f7d1cp-20));

    // b = v - n*ln2, the leftover the polynomial takes. never bigger than ln2/2
    const t = @mulAdd(V, -n, ln2_hi, v);
    const b = @mulAdd(V, -n, ln2_lo, t);

    // e^b - 1 on |b| < ln2/2: taylor's 1, 1/2, 1/6, 1/24, 1/120 with minimax nudges
    const c1 = @as(V, @splat(0x1.ffffecp-1));
    const c2 = @as(V, @splat(0x1.fffdb6p-2));
    const c3 = @as(V, @splat(0x1.555e66p-3));
    const c4 = @as(V, @splat(0x1.573e2ep-5));
    const c5 = @as(V, @splat(0x1.0e4020p-7));

    // p1 and p2 do not depend on each other, so the chain is 3 deep, not 5
    const u = b * b;
    const p1 = @mulAdd(V, c3, b, c2);
    const p2 = @mulAdd(V, c5, b, c4);
    const mid = @mulAdd(V, p2, u, p1);
    const j = @mulAdd(V, mid, u, c1 * b);

    const e = @as(U, @bitCast(z)) << @as(@Vector(4, u5), @splat(23));
    const one_bits = @as(U, @bitCast(@as(V, @splat(1.0))));
    const k = @as(V, @bitCast(one_bits +% e));

    return @mulAdd(V, j, k, k);
}
```

```
gelu, 3072 elements a layer, us/call at 12 threads

  version                                    us/call   ns/elem
  std.math.tanh, scalar                        28.60      9.31
  @exp, scalar, the sigmoid identity           19.68      6.41
  expVec, 4 wide, no call at all                1.42      0.46

  the tanh to exp step was an exact rewrite, 1 + tanh(y) = 2*sigmoid(2y),
  and bought 1.45x. the exp to expVec step bought 13.8x.
```

**completed:** matmulKSlice and the k-split decode path, with the pool's
scratch buffer behind it and the j-split kept for prefill. matmulSlice
renamed to matmulJSlice to pair with it. expVec written from the magic
number up, and gelu rewritten four wide through it, which moved gelu's
tests off bit-exactness. the day-one scaffolding deleted from main, the
readme rebuilt around the per-optimisation table, speed.sh taught
--threads, and every speed commit re-measured in its own worktree. 128
greedy tokens at 4.36 ms each, 229.4 tokens/second on twelve threads,
48.4% of the memory roof, ids still identical to pytorch. 125 tests.

## 2026-12-15

### 1. the fma keeps a running total

fmla in assembly maintains a running total. if the destination is d, then the
thing being added is d, and the product of the two other numbers goes into it.
so what matters is which value gets added, and we have to make sure that value
is the accumulator. in zig that means it comes last, because @mulAdd(a, b, c)
is a*b + c. if we follow the same shape as fmla it is one instruction. if we do
not, the extra instructions needed to get there pile up: one to build the
destination, one to carry the answer back out.

```
the same two flops, one operand order apart

  acc[j] = @mulAdd(V, acc[j], m, one);   // acc*m + 1

    fmov.4s  v21, #1.0          build the destination
    fmla.4s  v21, v25, v3[0]    v21 = 1 + acc*m
    mov.16b  v25, v19           the old acc is still a source

  acc[j] = @mulAdd(V, m, m, acc[j]);     // m*m + acc

    fmla.4s  v24, v17, v17

  16 chains, 100M iterations, one thread

    acc*m + 1      63.1 GFLOP/s
    m*m + acc     107.1 GFLOP/s
```

### 2. the answer was lying

the multiply inside it was cut, the multiplication with 1.0, because m times
1.0 is the same m. so what we got, the answer, it was lying: it was actually
half the floating point operations we had expected, because one multiply got
cut out of every one of them. it slipped through because it sat under the
ceiling and moved in the direction we expected, so there was nothing to make us
suspicious.

```
version 2, m*1 + acc, one thread

  loop body      16 x fadd.4s     16 instructions, 16 flops
  printed        73.1 GFLOP/s
  real           36.5 GFLOP/s
  the ceiling   134 GFLOP/s      4 pipes x 4 lanes x 2 flops x 4.2 GHz
```

### 3. quantization, because the next step is memory

- right now we are at 229.4 tokens a second, 4.36 ms a token, 48.4% of the
  memory roof. so the next step is to optimise for memory.
- weights take a lot of space just because they are f32, and each f32 takes 4
  bytes. so let's do integer. an integer takes only 1 byte.
- converting a weight into an integer makes a loss, so we also store a d, which
  converts that integer back into the nearest float.

$$\hat{w}_j = q_j \cdot d$$

- the difference between that nearest float and our actual weight is the cost
  we are paying on quantization. rounding to the nearest tick bounds it.

$$|\hat{w}_j - w_j| \le \frac{d}{2}$$

- d is the absolute maximum weight in the group, by 127.

$$d = \frac{\max_j |w_j|}{127}$$

- the 127 is what stretches the weight into the i8 range, and it does that when
  we quantize, not when we read back. reading back is only the integer times d,
  and the 127 is dividing inside it.

$$\frac{w_j}{d} = \frac{w_j}{\max_j |w_j|} \times 127$$

- and we do quantization in groups, so that the outlier for one group does not
  hurt any other group.

```
h.0.mlp.c_fc.weight, 2359296 weights, abs max 4.587719, abs median 0.078840

  per-32 amax        min 0.024634   median 0.353004   max 4.587719

  one scale, tensor    max abs err 0.018062   mean abs err 0.009035
  one scale, per 32    max abs err 0.017238   mean abs err 0.000689

  q8_0 is 32 int8 and one f16 scale, 34 bytes against 128, 3.765x smaller
```

### 4. the running sums do not fit in registers

in matrix multiplication, the normal one, the output is a running sum and we
take one input at a time. so every output is live at once, and to hold all of
them we do not have sufficient registers. they live in memory instead, and
every four weights costs a load of the running sum and a store of it back. in
f32 that hid behind the wait for the weights. once we quantize, the wait is
3.765x smaller and the loads and stores are what we are paying for. so this
needs to be fixed.

```
decode, 12 threads, per token, from --prof

  kernel          us      bytes     GB/s   of the roof
  logits       244.6    41.0 MB    167.7       72%    one output at a time
  qkv          389.9    21.2 MB
  attn_proj    204.2     7.1 MB
  fc           469.0    28.3 MB
  mlp_proj     705.4    28.3 MB
  four blocks 1768.5    90.2 MB     51.0       22%    one input at a time

  3.345 ms a token in f32, 2.454 in q8, so 299 to 408 tokens a second
  perplexity 27.5910 against pytorch's 27.9514, a drift of -1.289%
  159 of 183 ids agree, and every disagreement is a near tie
```

### 5. so we transpose in the quantize loop

matmulT was easier because it does not hold all the output running sums at
once. it keeps one, in a register, instead of all of them in memory. so we use
matmulT for all five matmuls, and we convert the matrix to its transpose in the
quantize loop. the transposed read is slower, but it is paid once at load, so
it balances out.

```
the same 49 tensors, read in the order the kernel wants

  kernel        us/token   before     bytes      GB/s   of the roof
  logits           259.4    244.6    41.0 MB    158.1       68%
  mlp_proj         247.1    705.4    28.3 MB
  fc               219.0    469.0    28.3 MB
  qkv              196.9    389.9    21.2 MB
  attn_proj         94.0    204.2     7.1 MB
  four blocks      757.0   1768.5    90.2 MB    119.2       51%
  all five        1016.4   2013.1   131.2 MB    129.1       55%

  decode, batch 1, greedy, f32 activations, 12 threads, positions 8..128

  f32              3.345 ms a token    299 tokens a second
  q8, one input    2.454 ms a token    408
  q8, transposed   1.293 ms a token    773    so 2.59x over f32

  quantizing costs 178 ms warm, 899 ms cold, and is paid once
  perplexity 27.4639 against pytorch's 27.9514, a drift of -1.744%
  matmuls are now 1016 of 1264 us, so the other fifth is everything else
```

**completed:** quantizeQ8 and the q8_0 block layout, Model.quantize carving one
131 MB slab for all 49 tensors, the two q8 kernels (k-split and transposed), the
block weights transposed at load, --quant, --quant-check, --q8ops and --score,
the three-layer correctness gate in ref/ (ids, logits, perplexity) that replaced
the 32/32 equality check, and the ablation harness gaining a flags field.

## 2026-12-16

### 6. the decode loop has no single rate

the decode loop has no single rate because the kv cache keeps growing every
step. so at the start it could be 988 and later, by position 320, something
like 309. so i do 5 runs and take the median of that for the tokens per
second. and currently it's 739.5 tokens per second.

```
  q8_0, 12 threads, batch 1, greedy, f32 activations, one quiet machine
  differences of the engine's own decode clock, 5 runs each, median

  positions      ms a token    tok/s
  3 to 9            1.012       988
  10 to 33          1.202       832
  34 to 65          1.307       765
  66 to 129         1.597       626
  130 to 193        2.023       494
  194 to 257        2.501       400
  258 to 385        3.238       309

  least squares over the midpoints:  t(pos) = 0.974 + 0.00687 * pos ms

  so 0.974 ms is weight bound and position independent, 1027 tok/s, and
  attention adds 6.87 us for every position already in the cache

  that walk reads 12 * 2 * 768 * 4 = 73.7 KB a position. one core reads at
  86.9 GB/s (--bandwidth, warm x16), so that should take 0.85 us, and 6.87 us
  is 8.1x off. it passes the weight bound part at position 142

  this line first said 22x, against 234 GB/s. 234 is the twelve thread figure
  and these three kernels are serial, so it was the wrong roof to divide by
```

**completed:** the drift report (perplexity f32 against q8 on a fixed 183 token
passage, in process, no python) printed on every --quant run, the engine timing
its own decode loop and stating its terms, the --prof caption, the ablation
harness moved to the slope basis with all three thread counts measured fresh and
the transpose row added, docs/measuring.md covering every flag and script,
speed.sh rewritten around the engine's clock, and predict.sh and gen.sh fixed.
## 2026-12-17

### 7. vector accumulators in scores, and why the win was small

we sped up scores a little by actually employing the vector accumulators,
because we were computing a dot product of 64 numbers, so the adds were
happening 64 times in a row. but as this loop was small compared to the matmul,
which was 768, we had a smaller win, 1.39x and not the 7x we got in the matrix
multiplication.

this win is small because we have 64 numbers and we have to zero the
accumulators at the start and fold it back to one number at the end. this cost
is paid every 4 iterations, but in matrix multiplication we pay it every 48, so
that's why.

```zig
// before: one running total, 64 additions each waiting on the one before it
var sum: f32 = 0;
for (0..hd) |i| sum += q.data[q_base + i] * k.data[k_base + i];

// after: four independent chains, four deep instead of sixty-four
var acc: [4]V = @splat(@splat(0));
var i: usize = 0;

while (i + 16 <= hd) : (i += 16) {
    inline for (0..4) |g| {
        const qv = @as(*align(1) const V, @ptrCast(q.data.ptr + q_base + i + g * 4)).*;
        const kv = @as(*align(1) const V, @ptrCast(k.data.ptr + k_base + i + g * 4)).*;
        acc[g] += qv * kv;
    }
}
var v: V = @splat(0);
for (acc) |x| v += x;
var sum = @reduce(.Add, v);
while (i < hd) : (i += 1) sum += q.data[q_base + i] * k.data[k_base + i];
```

```
scores, per position per token, 12 blocks, mean position 14 against 194

  version                      us a position    GB/s    cycles a dot product
  one running total                    3.495    10.5                     100
  4 x @Vector(4, f32)                  2.511    14.7                      72

  the fold is four @splat zeroes, three lane-wise adds and one @reduce.
  at hd = 64 the 16-wide loop runs 4 times, so that cost lands every 16
  vector fmas. in the logits matmul K is 768, so it runs 48 times and the
  same cost lands every 192
```
## 2026-12-29

### 8. fused attention: the row becomes the outer loop

fusing is just every operation on one row, then we move on to the next row. and
then we pass different heads to different workers. that's all the optimization
we are doing here.

fusing just helps us not dispatch each of these three kernels every time,
because the thread dispatch will also take time. the major win will come from
threading across several heads.

```
before                          after
for every row: scores           for every row:
for every row: softmax              scores, softmax, attnOut
for every row: attnOut              for that one row

  same arithmetic, different order. the outer loop stops being the operation
  and becomes the row. what that is worth, largest first:

    one pool barrier a block instead of three, 11 us a token instead of 34
    the mask is a slice length, pos+1, not a compare and an -inf store
    stage 2 normalises in place, so probs_pool is dead on this path
    the scores stay in l1 for stages 2 and 3, worth about 0.3% and no more:
      the table is 9.4 kb a block against a 64 kb l1, so it was already
      staying there across the three kernels

  and the reason it is safe at all: nothing in attention crosses heads, so
  12 rows across 12 workers need no reduction

  the split of the two effects, at position 194, one block

    serial                                  90.14 us
    12 workers, three dispatches            10.36 us      8.7x
    12 workers, one dispatch                 8.46 us     10.7x

  so threading is 8.7x of it and fusing is the 1.2x on top. expect nearer 6x
  than 10.7x: 5 performance cores against 10 efficiency ones, and run waits
  for the slowest worker
```

**completed:** attentionPool and attentionSlice, the three attention stages
fused into one loop over (head, asker) rows and split across the pool, wired
behind n_q == 1 with prefill left on the three kernels, plus a .attention prof
stage; six tests for it, pinned against scores + softmax + attnOut as the oracle
and checked by mutating the kernel five ways; the gate's logit check rebuilt
around |d| <= atol + rtol * |want| with atol taken from the measured worst case
rather than picked, q8 runs judged on perplexity instead, both paths exiting
non-zero on failure and all three verdicts mutation tested; the one core roof
corrected from the twelve thread 234 GB/s to the 86.9 GB/s --bandwidth actually
prints; speed.sh reporting the interquartile range instead of the full span, and
ablation_svg.py taught to ignore the second table; the tenth and eleventh
ablation rows measured, PIX_SLOPE added to force one instrument, and the chart
redrawn at 11 rows; and the README cut from 658 lines to 256 with every
rationale moved to docs/decisions.md.

  measured: attention 5.623 -> 1.106 us a cached position, 5.08x, and the
  crossover with the weight bound term from position 158 to 499; the decode
  curve t(pos) = 1.027 + 0.00206 * pos ms, remeasured after the kernel landed
  from 0.927 + 0.00588 before it; 749.8 -> 912.0 tok/s at positions 3 to 129,
  21 runs, iqr 2.5%, taken after ten minutes of idle because forty minutes of
  continuous measurement had walked the median down to 851; the ablation's own
  clock reading 756.1 -> 900.1, 1.19x, and 18.83x cumulative over day 5; and
  twelve threads still winning monotonically, 134.7 / 361.7 / 900.1, against a
  guess that four or six might beat it on barrier cost.

  the thing we both got wrong: dropping the f64 denominator cost nothing at all.
  what cost 2x on the gate, max abs 0.000519 to 0.001026, was replacing the
  divide with one reciprocal and 195 multiplies, which rounds twice where a
  divide rounds once.
