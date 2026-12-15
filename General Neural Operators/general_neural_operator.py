import jax.numpy as jnp
import jax
import flax.nnx as nnx
import numpy as np
from typing import Callable

class NeuralOperatorLayer(nnx.Module):
    def __init__(self,
        in_channels, 
        out_channels, 
        kernel:nnx.Module, 
        activation: Callable[[jax.Array], jax.Array] | nnx.gelu, 
        *,
        rngs:nnx.Rngs 
    ):

        self.local_branch = nnx.Linear(in_channels, out_channels, rngs=rngs)
        self.global_kernel = kernel
        self.activation = activation
        pass

    def __call__(self, v:jax.Array):
        
        return self.activation(self.local_branch(v)+ self.global_kernel(v)) 

