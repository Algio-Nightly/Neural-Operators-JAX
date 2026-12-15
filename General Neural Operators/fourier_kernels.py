import jax
import jax.numpy as jnp
import flax.nnx as nnx


class FourierKernel1d(nnx.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: int,
        *,
        rngs: nnx.Rngs,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1/(in_channels*out_channels)
        shape = (modes, in_channels, out_channels) # Shape of the Weigths

        self.W_real = nnx.Param(scale*jax.random.uniform(rngs.params(), shape, minval=-1, maxval=1))
        self.W_imaginary = nnx.Param(scale*jax.random.uniform(rngs.params(), shape, minval=-1, maxval=1))


    def __call__(self, x:jax.Array):
        batch, n, _ = x.shape

        x_ft = jnp.fft.rfft(x, axis = 1)

        m = min(self.modes, x_ft.shape[1])

        W = self.W_real[...][:m] +1j * self.W_imaginary[...][:m]

        out_ft_lowest_frequencies = jnp.einsum("bmi,mio->bmo", x_ft[:, :m, :], W)
        out_ft = jnp.zeros((batch, x_ft.shape[1], self.out_channels), dtype=x_ft.dtype)
        out_ft = out_ft.at[:, :m, :].set(out_ft_lowest_frequencies)

        return jnp.fft.irfft(out_ft, n=n , axis = 1)

