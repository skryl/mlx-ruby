.. _layers:

.. currentmodule:: mlx.nn

Layers
------

.. autosummary::
   :toctree: _autosummary
   :template: nn-module-template.rst

   ALiBi
   AllToShardedLinear
   AvgPool1d
   AvgPool2d
   AvgPool3d
   BatchNorm
   Bilinear
   CELU
   Conv1d
   Conv2d
   Conv3d
   ConvTranspose1d
   ConvTranspose2d
   ConvTranspose3d
   Dropout
   Dropout2d
   Dropout3d
   ELU
   Embedding
   GELU
   GLU
   GroupNorm
   GRU
   HardShrink
   Hardswish
   HardTanh
   Identity
   InstanceNorm
   LayerNorm
   LeakyReLU
   Linear
   LogSigmoid
   LogSoftmax
   LSTM
   MaxPool1d
   MaxPool2d
   MaxPool3d
   Mish
   MultiHeadAttention
   PReLU
   QQLinear
   QuantizedAllToShardedLinear
   QuantizedEmbedding
   QuantizedLinear
   QuantizedShardedToAllLinear
   ReLU
   ReLU2
   ReLU6
   RMSNorm
   RNN
   RoPE
   SELU
   Sequential
   ShardedToAllLinear
   Sigmoid
   SiLU
   SinusoidalPositionalEncoding
   Softmax
   Softmin
   Softplus
   Softshrink
   Softsign
   Step
   Tanh
   Transformer
   TransformerDecoder
   TransformerDecoderLayer
   TransformerEncoder
   TransformerEncoderLayer
   Upsample

CPU projections on x86-64 Linux
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bias-free ``MLX::NN::Linear`` and ``MLX::NN::Embedding#as_linear``
compute independent output channels in parallel with SSE2. For longer
prompts, up to eight rows reuse the same weights. This path requires
matching float16 or bfloat16 inputs and weights, an input width divisible
by four and an output width divisible by eight. Traced inputs and
unsupported layouts use ordinary MLX matrix multiplication.

In evaluation mode, ``MLX::NN::QuantizedLinear`` and
``MLX::NN::QuantizedEmbedding#as_linear`` can reuse a decoded 4-bit
weight across up to 32 input rows. During single-token decoding they
compute four output channels together when the output width is a
multiple of four. This path supports affine groups of 64 with
matching float16 or bfloat16 activations, scales and
biases. It accumulates in float32 and accepts the standard MLX packed
weights. Training, tracing and other formats use MLX's usual quantized
matrix multiplication. No checkpoint conversion is needed.
