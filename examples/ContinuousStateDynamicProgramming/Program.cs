using ChebyshevSharp.DynamicProgramming;

namespace ContinuousStateDynamicProgramming;

public static class Program
{
    public static void Main()
    {
        Print("dynamic asset allocation", "Wealth", AssetAllocation(), [50.0, 100.0, 150.0, 200.0]);
        Console.WriteLine();
        Print("stochastic growth", "Capital", StochasticGrowth(), [1.0, 2.0, 4.0, 6.0]);
    }

    public static FiniteHorizonBellmanProblem AssetAllocation()
    {
        double[] riskyReturns = [-0.10, 0.18];
        double[] probabilities = [0.45, 0.55];
        const double riskFreeReturn = 0.02;

        return new FiniteHorizonBellmanProblem(
            StepCount: 3,
            // Wealth between 50 and 200 can reach 36 to 329 in three steps.
            StateLower: 10.0,
            StateUpper: 800.0,
            StateNodeCount: 61,
            Actions: [new(0, "cash", 0.0), new(1, "balanced", 0.5), new(2, "risky", 1.0)],
            TerminalValue: Math.Sqrt,
            ActionValue: (_, wealth, action, nextValue) =>
            {
                double riskyWeight = action.Value;
                double expected = 0.0;
                for (int i = 0; i < riskyReturns.Length; i++)
                {
                    double grossReturn = (1.0 - riskyWeight) * (1.0 + riskFreeReturn)
                        + riskyWeight * (1.0 + riskyReturns[i]);
                    expected += probabilities[i] * nextValue(wealth * grossReturn);
                }

                return expected;
            });
    }

    public static FiniteHorizonBellmanProblem StochasticGrowth()
    {
        double[] productivityShocks = [0.9, 1.1];
        const double beta = 0.95;
        const double alpha = 0.35;

        return new FiniteHorizonBellmanProblem(
            StepCount: 4,
            // From any capital in this range, next capital is between 0.06 and 1.4.
            StateLower: 0.05,
            StateUpper: 8.0,
            StateNodeCount: 65,
            Actions: [new(0, "save-20", 0.20), new(1, "save-40", 0.40), new(2, "save-60", 0.60)],
            TerminalValue: capital => Math.Log(1.0 + capital),
            ActionValue: (_, capital, action, nextValue) =>
            {
                double output = Math.Pow(capital, alpha);
                double savings = action.Value * output;
                double expectedNext = 0.0;
                foreach (double shock in productivityShocks)
                {
                    expectedNext += 0.5 * nextValue(shock * savings);
                }

                return Math.Log(output - savings) + beta * expectedNext;
            });
    }

    /// <summary>
    /// The exact value, found by following every action and shock. Both examples have few enough
    /// branches for this; the work grows exponentially with the number of steps.
    /// </summary>
    public static double ExactValue(FiniteHorizonBellmanProblem problem, double state, int step = 0)
        => step == problem.StepCount
            ? problem.TerminalValue(state)
            : problem.Actions.Max(action => problem.ActionValue(
                new BellmanStepContext(step, problem.StepCount),
                state,
                action,
                next => ExactValue(problem, next, step + 1)));

    private static void Print(string title, string stateName, FiniteHorizonBellmanProblem problem, double[] states)
    {
        FiniteHorizonBellmanModel model = new FiniteHorizonBellmanSolver().Solve(problem);

        Console.WriteLine($"Continuous-state DP: {title}");
        Console.WriteLine($"{stateName} | value | exact value | action | dV/d{stateName}");
        foreach (double state in states)
        {
            BellmanEvaluation evaluation = model.Evaluate(state);
            Console.WriteLine(
                $"{state,7:F1} | {evaluation.Value,8:F5} | {ExactValue(problem, state),8:F5} | {evaluation.Action.Name,-8} | {evaluation.FirstDerivative,8:F5}");
        }

        Console.WriteLine($"Build evaluations: {model.BuildEvaluations}");
        Console.WriteLine($"Lookups outside the state range: {model.ClampedLookups}");
    }
}
