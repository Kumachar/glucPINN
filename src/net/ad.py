import torch
from torch import autograd
import torch.autograd.forward_ad as fwAD


def ad(sol_in: torch.Tensor, t_in: torch.Tensor):
    """
    Compute the partial derivative of an output with respect to an input.

    Args:
        sol_in: solution of the NN of shape torch.Size([length(t)])
        t_in: timepoints at which the NN was evaluated, of shape torch.Size([length(t)])

    Returns:
        dNN_dt: gradient of sol_in with respect to t_in
    """
    # For backpropagation one pass is required
    dNN_dt = autograd.grad(
        sol_in,
        t_in,
        grad_outputs=torch.ones_like(sol_in),
        create_graph=True,
        retain_graph=True # Needed to then reuse the graph for the training backward step
    )
    return dNN_dt[0]


def forward_mode_ad(model: torch.nn.Module, t_in: torch.Tensor) -> torch.Tensor:
    """
    Take advantage of fowared-mode automatic differentiation to compute the gradients of all the
    variables wrt time in one pass.
    """
    
    with fwAD.dual_level():
        dual_input = fwAD.make_dual(t_in, torch.ones_like(t_in))
        dual_output = model(dual_input)

        jvp = fwAD.unpack_dual(dual_output).tangent
        return jvp
