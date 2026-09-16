import torch

from optisearch.dsl.nodes import (
    Abs,
    Add,
    BiasCorrect,
    BlockCosSim,
    BlockMask,
    BlockRMS,
    Centralize,
    Clamp,
    ClipNorm,
    ColMean,
    ColRMS,
    Const,
    DebiasWeight,
    Diag,
    Div,
    EvalEnv,
    Grad,
    Lerp,
    Max,
    Mean,
    Min,
    Mul,
    Neg,
    Node,
    Norm,
    Outer,
    Param,
    Pow,
    Rectify,
    RowMean,
    RowRMS,
    Rsqrt,
    Sigmoid,
    Sign,
    Sqrt,
    Square,
    StateRef,
    StepValue,
    Sub,
    Transpose,
)


def env(grad, state=None, step=1, param=None, **hyperparams):
    return EvalEnv(grad=grad, state=state or {}, step=step, hyperparams=hyperparams, param=param)


def test_grad_and_state_ref():
    g = torch.tensor([1.0, -2.0])
    m = torch.tensor([0.5, 0.5])
    e = env(g, state={"m": m})
    assert torch.equal(Grad().eval(e), g)
    assert torch.equal(StateRef("m").eval(e), m)


def test_const_matches_dtype_and_device():
    g = torch.tensor([1.0, 2.0])
    e = env(g, lr=0.001)
    out = Const("lr").eval(e)
    assert out.dtype == g.dtype
    assert torch.allclose(out, torch.tensor(0.001))


def test_sign_abs_square_neg():
    g = torch.tensor([-2.0, 0.0, 3.0])
    e = env(g)
    assert torch.equal(Sign(Grad()).eval(e), torch.tensor([-1.0, 0.0, 1.0]))
    assert torch.equal(Abs(Grad()).eval(e), torch.tensor([2.0, 0.0, 3.0]))
    assert torch.equal(Square(Grad()).eval(e), torch.tensor([4.0, 0.0, 9.0]))
    assert torch.equal(Neg(Grad()).eval(e), torch.tensor([2.0, 0.0, -3.0]))


def test_sqrt_clamps_negative_to_zero():
    e = env(torch.tensor([-1.0, 4.0]))
    out = Sqrt(Grad()).eval(e)
    assert torch.equal(out, torch.tensor([0.0, 2.0]))


def test_rsqrt_eps_is_outside_sqrt():
    # 1/(sqrt(x)+eps), NOT 1/sqrt(x+eps) -- must diverge from the "eps
    # inside" formula precisely where it matters: x close to 0.
    e = env(torch.tensor([0.0]), eps=0.1)
    out = Rsqrt("eps", Grad()).eval(e)
    expected_outside = 1.0 / (torch.sqrt(torch.tensor([0.0])) + 0.1)
    expected_inside = 1.0 / torch.sqrt(torch.tensor([0.0]) + 0.1)
    assert torch.allclose(out, expected_outside)
    assert not torch.allclose(out, expected_inside)


def test_centralize_noop_on_1d():
    g = torch.tensor([1.0, 2.0, 3.0])
    e = env(g)
    assert torch.equal(Centralize(Grad()).eval(e), g)


def test_centralize_subtracts_mean_over_non_batch_dims():
    g = torch.tensor([[1.0, 3.0], [10.0, 20.0]])
    e = env(g)
    out = Centralize(Grad()).eval(e)
    expected = g - g.mean(dim=1, keepdim=True)
    assert torch.allclose(out, expected)
    assert torch.allclose(out.mean(dim=1), torch.zeros(2))


def test_clip_norm_scales_down_when_over_max_and_noop_when_under():
    e = env(torch.tensor([3.0, 4.0]), max_norm=2.5)  # norm = 5.0
    out = ClipNorm("max_norm", Grad()).eval(e)
    assert torch.allclose(out.norm(), torch.tensor(2.5), atol=1e-3)

    e_small = env(torch.tensor([0.3, 0.4]), max_norm=2.5)  # norm = 0.5
    out_small = ClipNorm("max_norm", Grad()).eval(e_small)
    assert torch.allclose(out_small, torch.tensor([0.3, 0.4]))


def test_add_sub_mul_div():
    e = env(torch.tensor([6.0]), state={"m": torch.tensor([2.0])})
    assert torch.equal(Add(Grad(), StateRef("m")).eval(e), torch.tensor([8.0]))
    assert torch.equal(Sub(Grad(), StateRef("m")).eval(e), torch.tensor([4.0]))
    assert torch.equal(Mul(Grad(), StateRef("m")).eval(e), torch.tensor([12.0]))
    assert torch.equal(Div(Grad(), StateRef("m")).eval(e), torch.tensor([3.0]))


def test_max_is_elementwise_and_broadcasts():
    e = env(torch.tensor([1.0, 5.0]), state={"m": torch.tensor([3.0, 3.0])})
    assert torch.equal(Max(Grad(), StateRef("m")).eval(e), torch.tensor([3.0, 5.0]))

    e_const = env(torch.tensor([-2.0, 2.0]), zero=0.0)
    assert torch.equal(Max(Grad(), Const("zero")).eval(e_const), torch.tensor([0.0, 2.0]))


def test_lerp_direction():
    # Lerp(beta)(a, b) = beta*a + (1-beta)*b
    e = env(torch.tensor([10.0]), state={"m": torch.tensor([0.0])}, beta=0.9)
    out = Lerp("beta", StateRef("m"), Grad()).eval(e)
    assert torch.allclose(out, torch.tensor([1.0]))  # 0.9*0 + 0.1*10


def test_bias_correct():
    e = env(torch.tensor([1.0]), beta=0.9, step=1)
    out = BiasCorrect("beta", Grad()).eval(e)
    expected = torch.tensor([1.0]) / (1 - 0.9**1)
    assert torch.allclose(out, expected)


def test_to_dict_from_dict_round_trip():
    tree = Sign(Lerp("beta1", StateRef("m"), Grad()))
    d = tree.to_dict()
    restored = Node.from_dict(d)
    assert restored == tree

    e = env(torch.tensor([1.0, -2.0]), state={"m": torch.tensor([0.5, -0.5])}, beta1=0.9)
    assert torch.equal(tree.eval(e), restored.eval(e))


def test_children_traversal():
    tree = Add(Sign(Grad()), StateRef("m"))
    kids = tree.children()
    assert len(kids) == 2
    assert isinstance(kids[0], Sign)
    assert isinstance(kids[1], StateRef)
    assert kids[0].children() == [Grad()]


def test_param_reads_current_parameter_value():
    e = env(torch.tensor([0.0]), param=torch.tensor([4.0, -5.0]))
    assert torch.equal(Param().eval(e), torch.tensor([4.0, -5.0]))


def test_step_value_matches_env_step():
    e = env(torch.tensor([1.0]), step=7)
    assert torch.equal(StepValue().eval(e), torch.tensor(7.0))


def test_norm_and_mean_are_whole_tensor_scalars():
    e = env(torch.tensor([3.0, 4.0]))
    assert torch.allclose(Norm(Grad()).eval(e), torch.tensor(5.0))
    assert torch.allclose(Mean(Grad()).eval(e), torch.tensor(3.5))


def test_pow_with_fixed_exponent():
    e = env(torch.tensor([9.0, 16.0]), p=0.5)
    assert torch.allclose(Pow("p", Grad()).eval(e), torch.tensor([3.0, 4.0]))


def test_pow_clamps_negative_base_to_avoid_nan():
    e = env(torch.tensor([-4.0]), p=0.5)
    out = Pow("p", Grad()).eval(e)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, torch.tensor([0.0]))


def test_clamp_bounds_are_expressions_not_fixed_keys():
    e = env(torch.tensor([5.0, -5.0, 0.0]), lo=-1.0, hi=1.0)
    out = Clamp(Grad(), Const("lo"), Const("hi")).eval(e)
    assert torch.equal(out, torch.tensor([1.0, -1.0, 0.0]))


def test_min_is_elementwise():
    e = env(torch.tensor([1.0, 5.0]), state={"m": torch.tensor([3.0, 3.0])})
    assert torch.equal(Min(Grad(), StateRef("m")).eval(e), torch.tensor([1.0, 3.0]))


def test_debias_weight_matches_bias_correct_denominator():
    # DebiasWeight(beta) should be exactly the denominator BiasCorrect(beta,
    # inner) divides `inner` by -- i.e. grad / DebiasWeight == BiasCorrect(grad).
    e = env(torch.tensor([10.0]), step=5, beta=0.9)
    dw = DebiasWeight("beta").eval(e)
    assert torch.allclose(e.grad / dw, BiasCorrect("beta", Grad()).eval(e))
    assert torch.allclose(dw, torch.tensor(1 - 0.9**5))


def test_rectify_is_zero_below_threshold_and_positive_above():
    below = env(torch.tensor([1.0]), step=1, beta2=0.999, thr=5.0)
    above = env(torch.tensor([1.0]), step=500, beta2=0.999, thr=5.0)
    assert Rectify("beta2", "thr").eval(below).item() == 0.0
    assert Rectify("beta2", "thr").eval(above).item() > 0.0


def test_sigmoid():
    e = env(torch.tensor([0.0, 100.0, -100.0]))
    out = Sigmoid(Grad()).eval(e)
    assert torch.allclose(out, torch.tensor([0.5, 1.0, 0.0]), atol=1e-6)


def test_transpose_square_2d_and_noop_on_1d():
    g = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    e = env(g)
    assert torch.equal(Transpose(Grad()).eval(e), g.t())

    g1d = torch.tensor([1.0, 2.0, 3.0])
    e1d = env(g1d)
    assert torch.equal(Transpose(Grad()).eval(e1d), g1d)


def test_transpose_is_a_noop_on_non_square_matrices():
    # Regression: an earlier version transposed unconditionally, so
    # Transpose(Grad()) on a (2, 3) parameter's own gradient produced shape
    # (3, 2) -- breaking the shape invariant every node here must preserve
    # (most real nn.Linear weights are non-square). Swapping dims here must
    # never change the tensor's own shape.
    g = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    e = env(g)
    out = Transpose(Grad()).eval(e)
    assert out.shape == g.shape
    assert torch.equal(out, g)


def test_diag_zeroes_off_diagonal_and_noop_on_1d():
    g = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    e = env(g)
    expected = torch.tensor([[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 9.0]])
    assert torch.equal(Diag(Grad()).eval(e), expected)

    g1d = torch.tensor([1.0, 2.0, 3.0])
    e1d = env(g1d)
    assert torch.equal(Diag(Grad()).eval(e1d), g1d)


def test_row_col_mean_reduce_expected_dims():
    g = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    e = env(g)
    assert torch.allclose(RowMean(Grad()).eval(e), torch.tensor([[1.5], [3.5]]))
    assert torch.allclose(ColMean(Grad()).eval(e), torch.tensor([[2.0, 3.0]]))

    g1d = torch.tensor([1.0, 2.0, 3.0])
    e1d = env(g1d)
    # No row/column distinction left for a 1-D tensor -- both degenerate to
    # the same whole-tensor scalar.
    assert torch.allclose(RowMean(Grad()).eval(e1d), torch.tensor([2.0]))
    assert torch.allclose(ColMean(Grad()).eval(e1d), torch.tensor([2.0]))


def test_row_col_rms():
    g = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    e = env(g)
    row_rms = RowRMS(Grad()).eval(e)
    assert torch.allclose(row_rms, torch.tensor([[5.0 / (2**0.5)], [0.0]]))

    col_rms = ColRMS(Grad()).eval(e)
    expected_col = torch.sqrt(torch.tensor([(9.0 + 0.0) / 2, (16.0 + 0.0) / 2]))
    assert torch.allclose(col_rms, expected_col.reshape(1, 2))


def test_outer_reconstructs_rank1_matrix_from_row_col_means():
    g = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    e = env(g)
    out = Outer(RowMean(Grad()), ColMean(Grad())).eval(e)
    assert torch.allclose(out, torch.tensor([[3.0, 4.5], [7.0, 10.5]]))


def test_outer_degenerates_to_elementwise_mul_for_full_shaped_operands():
    g = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    m = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    e = env(g, state={"m": m})
    assert torch.equal(Outer(Grad(), StateRef("m")).eval(e), g * m)


def test_outer_never_changes_shape_for_a_1d_parameter():
    # Regression: an earlier version unconditionally promoted any ndim<=1
    # operand to an explicit row/column vector, so Outer(Grad(), Grad()) on
    # a 1-D (bias-shaped) parameter silently produced a 2-D (n, n) matrix
    # instead of keeping shape (n,) -- which crashed the compiler's
    # in-place `p.add_` the moment this DSL applied it to a real 1-D
    # parameter (see `dsl/compiler.py`: one genome runs against every
    # parameter regardless of shape).
    g = torch.tensor([1.0, 2.0, 3.0])
    e = env(g, param=g)
    out = Outer(Grad(), Grad()).eval(e)
    assert out.shape == g.shape
    assert torch.equal(out, g * g)


def test_outer_promotes_matching_length_vectors_for_a_real_matrix_param():
    param = torch.zeros(2, 3)
    row_vec = torch.tensor([1.0, 2.0])  # length == param.shape[0]
    col_vec = torch.tensor([10.0, 20.0, 30.0])  # length == param.shape[-1]
    e = env(torch.zeros(2, 3), state={"r": row_vec, "c": col_vec}, param=param)
    out = Outer(StateRef("r"), StateRef("c")).eval(e)
    assert out.shape == (2, 3)
    assert torch.equal(out, row_vec.reshape(-1, 1) * col_vec.reshape(1, -1))


def test_block_rms_recovers_constant_blocks():
    # Each 2x2 block is a constant value -- its RMS is exactly that value,
    # so BlockRMS should exactly reproduce the input.
    g = torch.tensor(
        [
            [1.0, 1.0, 2.0, 2.0],
            [1.0, 1.0, 2.0, 2.0],
            [3.0, 3.0, 4.0, 4.0],
            [3.0, 3.0, 4.0, 4.0],
        ]
    )
    e = env(g, block_size=2)
    out = BlockRMS("block_size", Grad()).eval(e)
    assert torch.allclose(out, g)


def test_block_mask_zeroes_low_rms_blocks():
    g = torch.tensor(
        [
            [1.0, 1.0, 2.0, 2.0],
            [1.0, 1.0, 2.0, 2.0],
            [3.0, 3.0, 4.0, 4.0],
            [3.0, 3.0, 4.0, 4.0],
        ]
    )
    e = env(g, block_size=2, thr=2.5)
    out = BlockMask("thr", "block_size", Grad()).eval(e)
    expected = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [3.0, 3.0, 4.0, 4.0],
            [3.0, 3.0, 4.0, 4.0],
        ]
    )
    assert torch.equal(out, expected)


def test_block_cossim_is_one_for_identical_and_minus_one_for_negated():
    g = torch.tensor(
        [
            [1.0, 1.0, 2.0, 2.0],
            [1.0, 1.0, 2.0, 2.0],
            [3.0, 3.0, 4.0, 4.0],
            [3.0, 3.0, 4.0, 4.0],
        ]
    )
    e = env(g, state={"m": g}, block_size=2)
    same = BlockCosSim("block_size", Grad(), StateRef("m")).eval(e)
    assert torch.allclose(same, torch.ones_like(g), atol=1e-5)

    e_neg = env(g, state={"m": -g}, block_size=2)
    opposite = BlockCosSim("block_size", Grad(), StateRef("m")).eval(e_neg)
    assert torch.allclose(opposite, -torch.ones_like(g), atol=1e-5)
