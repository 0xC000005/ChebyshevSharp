using ChebyshevSharp.DynamicProgramming;
using Example = ContinuousStateDynamicProgramming.Program;

namespace ChebyshevSharp.Tests.DynamicProgramming;

public sealed class FiniteHorizonBellmanSolverTests
{
    [Fact]
    public void Solver_selects_better_discrete_action_for_simple_one_step_problem()
    {
        var problem = new FiniteHorizonBellmanProblem(
            StepCount: 1,
            StateLower: 0.0,
            StateUpper: 2.0,
            StateNodeCount: 17,
            Actions: new[]
            {
                new BellmanAction(0, "low"),
                new BellmanAction(1, "high"),
            },
            TerminalValue: state => state,
            ActionValue: (context, state, action, nextValue) =>
                action.Index == 0 ? state : 2.0 * state);

        FiniteHorizonBellmanModel model = new FiniteHorizonBellmanSolver().Solve(problem);
        BellmanEvaluation evaluation = model.Evaluate(1.25);

        Assert.Equal(1, evaluation.Action.Index);
        Assert.Equal("high", evaluation.Action.Name);
        Assert.Equal(2.5, evaluation.Value, precision: 10);
        Assert.Equal(2.0, evaluation.FirstDerivative, precision: 8);
        Assert.Equal(0.0, evaluation.SecondDerivative, precision: 7);
        Assert.Equal(2, model.StepSolutions[0].ActionValues.Count);
    }

    // With square-root utility each action scales the value by a fixed factor, so the exact
    // answer is factor^3 * sqrt(wealth), using the all-risky factor because it is the largest.
    // The documentation quotes these accuracies for wealth between 50 and 200.
    [Fact]
    public void Asset_allocation_matches_the_closed_form()
    {
        double factor = 0.45 * Math.Sqrt(0.90) + 0.55 * Math.Sqrt(1.18);

        FiniteHorizonBellmanModel model = new FiniteHorizonBellmanSolver().Solve(Example.AssetAllocation());

        Assert.Equal(3 * 3 * 61, model.BuildEvaluations);
        for (double wealth = 50.0; wealth <= 200.0; wealth += 0.5)
        {
            double exact = Math.Pow(factor, 3) * Math.Sqrt(wealth);
            BellmanEvaluation evaluation = model.Evaluate(wealth);

            Assert.Equal("risky", evaluation.Action.Name);
            Assert.Equal(exact, evaluation.Value, 2.5e-4);
            Assert.Equal(1.0, evaluation.FirstDerivative / (0.5 * exact / wealth), 1.1e-3);
            Assert.Equal(1.0, evaluation.SecondDerivative / (-0.25 * exact / (wealth * wealth)), 0.06);
        }
    }

    [Theory]
    [InlineData(1.0, -2.627265)]
    [InlineData(2.0, -2.267503)]
    [InlineData(4.0, -1.907733)]
    [InlineData(6.0, -1.697278)]
    public void Stochastic_growth_matches_the_exact_value_and_action(double capital, double exact)
    {
        FiniteHorizonBellmanProblem problem = Example.StochasticGrowth();

        BellmanEvaluation evaluation = new FiniteHorizonBellmanSolver().Solve(problem).Evaluate(capital);

        Assert.Equal(exact, Example.ExactValue(problem, capital), 1e-6);
        Assert.Equal(exact, evaluation.Value, 2e-6);
        Assert.Equal("save-40", evaluation.Action.Name);
    }

    // The last step uses TerminalValue, which has no bounds. The step before it looks up the
    // solved value once per node, here at 3 nodes.
    [Theory]
    [InlineData(0.0, 0)]
    [InlineData(1.0, 3)]
    [InlineData(-1.0, 3)]
    public void Model_counts_lookups_outside_the_state_range(double move, int expected)
    {
        var problem = new FiniteHorizonBellmanProblem(
            StepCount: 2,
            StateLower: 0.0,
            StateUpper: 1.0,
            StateNodeCount: 3,
            Actions: [new BellmanAction(0, "move")],
            TerminalValue: state => state,
            ActionValue: (_, state, _, nextValue) => nextValue(state + move));

        Assert.Equal(expected, new FiniteHorizonBellmanSolver().Solve(problem).ClampedLookups);
    }

    [Fact]
    public void Solver_rejects_invalid_problem_definitions()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new FiniteHorizonBellmanProblem(
                StepCount: 0,
                StateLower: 0.0,
                StateUpper: 1.0,
                StateNodeCount: 5,
                Actions: [new BellmanAction(0, "a")],
                TerminalValue: state => state,
                ActionValue: (_, state, _, _) => state));

        Assert.Throws<ArgumentException>(() =>
            new FiniteHorizonBellmanProblem(
                StepCount: 1,
                StateLower: 0.0,
                StateUpper: 1.0,
                StateNodeCount: 5,
                Actions: [],
                TerminalValue: state => state,
                ActionValue: (_, state, _, _) => state));

        Assert.Throws<ArgumentNullException>(() =>
            new FiniteHorizonBellmanProblem(
                StepCount: 1,
                StateLower: 0.0,
                StateUpper: 1.0,
                StateNodeCount: 5,
                Actions: null!,
                TerminalValue: state => state,
                ActionValue: (_, state, _, _) => state));

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new FiniteHorizonBellmanProblem(
                StepCount: 1,
                StateLower: 0.0,
                StateUpper: 1.0,
                StateNodeCount: 5,
                Actions: [new BellmanAction(0, "a")],
                TerminalValue: state => state,
                ActionValue: (_, state, _, _) => state,
                MaxDerivativeOrder: 1));
    }

    [Fact]
    public void Model_rejects_evaluation_outside_state_domain()
    {
        var problem = new FiniteHorizonBellmanProblem(
            StepCount: 1,
            StateLower: 0.0,
            StateUpper: 1.0,
            StateNodeCount: 9,
            Actions: [new BellmanAction(0, "identity")],
            TerminalValue: state => state,
            ActionValue: (_, state, _, _) => state);

        FiniteHorizonBellmanModel model = new FiniteHorizonBellmanSolver().Solve(problem);

        Assert.Throws<ArgumentOutOfRangeException>(() => model.Evaluate(1.1));
    }
}
