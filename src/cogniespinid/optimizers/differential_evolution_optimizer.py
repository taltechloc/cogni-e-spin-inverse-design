# optimizers/differential_evolution_optimizer.py
import numpy as np

from cogniespinid.optimizers.base_optimizer import BaseOptimizer
from cogniespinid.optimizers.optimization_result import OptimizationResult

DEConfig = {
    "population_size": None,
    "generations": None,
    "crossover_rate": None,
    "mutation_factor": None,
    "strategy": None,  # "rand/1/bin" (default) or "current-to-best/1/bin"
    "early_stop_patience": None,
    "optimizer_type": "DE"
}


class DifferentialEvolutionOptimizer(BaseOptimizer):
    """
    Differential Evolution Optimizer for inverse design.
    """

    def __init__(self, definition, objective, boundaries):
        super().__init__(objective, boundaries, seed=definition.get("seed"))
        self.population_size = definition.get("population_size", 50)
        self.generations = definition.get("generations", 100)
        self.crossover_rate = definition.get("crossover_rate", 0.7)
        self.mutation_factor = definition.get("mutation_factor", 0.8)
        self.strategy = self._normalise_strategy(definition.get("strategy", "rand/1/bin"))
        self.early_stop_patience = definition.get("early_stop_patience", 50)
        self.dim = len(boundaries)

        self.lower_bounds = np.array([b[0] for b in boundaries])
        self.upper_bounds = np.array([b[1] for b in boundaries])

    def optimize(self, target):
        def obj_fun(x):
            return self.objective.evaluate(x, target)

        # Initialize population
        population = self.rng.uniform(self.lower_bounds, self.upper_bounds,
                                       size=(self.population_size, self.dim))
        fitness = self.objective.evaluate_many(population, target)

        best_idx = np.argmin(fitness)
        best_solution = population[best_idx].copy()
        best_fitness = fitness[best_idx]

        cost_history = [best_fitness]
        top_candidates = [(best_fitness, best_solution.copy())]
        no_improvement_counter = 0

        for gen in range(self.generations):
            new_population = population.copy()
            new_fitness = fitness.copy()
            improved_global = False

            batched = self.strategy == "rand/1/bin"
            trials, trial_fitness_all = [], None
            for i in range(self.population_size):
                # Mutation
                if batched:
                    idxs = [idx for idx in range(self.population_size) if idx != i]
                    a, b, c = population[self.rng.choice(idxs, 3, replace=False)]
                    mutant = a + self.mutation_factor * (b - c)
                else:  # current-to-best/1/bin uses the best solution as it improves
                    mutant = population[i] + self.mutation_factor * (best_solution - population[i])

                mutant = np.clip(mutant, self.lower_bounds, self.upper_bounds)

                # Crossover
                cross_points = self.rng.random(self.dim) < self.crossover_rate
                if not np.any(cross_points):
                    cross_points[self.rng.integers(0, self.dim)] = True

                trial = np.where(cross_points, mutant, population[i])
                if batched:
                    # rand/1/bin trials depend only on the current population: score them together
                    trials.append(trial)
                    continue
                self._select(i, trial, obj_fun(trial), fitness, new_population, new_fitness)
                if new_fitness[i] < best_fitness:
                    best_fitness, best_solution, improved_global = new_fitness[i], new_population[i].copy(), True

            if batched:
                trials = np.array(trials)
                trial_fitness_all = self.objective.evaluate_many(trials, target)
                for i in range(self.population_size):
                    self._select(i, trials[i], trial_fitness_all[i], fitness, new_population, new_fitness)
                    if new_fitness[i] < best_fitness:
                        best_fitness, best_solution, improved_global = new_fitness[i], new_population[i].copy(), True

            population = new_population
            fitness = new_fitness
            cost_history.append(best_fitness)

            # early stopping counts generations without improvement of the global best
            no_improvement_counter = 0 if improved_global else no_improvement_counter + 1

            # Update top candidates
            top_candidates += [(fitness[i], population[i].copy()) for i in range(self.population_size)]
            top_candidates = sorted(top_candidates, key=lambda t: t[0])[:5]

            if no_improvement_counter >= self.early_stop_patience:
                break

        predicted = self.objective.predict(best_solution)
        top_positions = [p for c, p in top_candidates]
        plots_data = {
            "cost_history": self.plot_cost_history(
                cost_history,
                xlabel="Generation",
                ylabel="Squared Error",
                title="Differential Evolution Convergence",
                label="Best Fitness"
            )
        }
        return OptimizationResult(
            best_candidates=best_solution,
            best_prediction=predicted,
            cost_history=cost_history,
            top_candidates=top_positions,
            n_iterations=len(cost_history),
            plots_data=plots_data
        )

    @staticmethod
    def _select(i, trial, trial_fitness, fitness, new_population, new_fitness):
        """Greedy one-to-one selection: the trial replaces individual i if it is better."""
        if trial_fitness < fitness[i]:
            new_population[i] = trial
            new_fitness[i] = trial_fitness

    @staticmethod
    def _normalise_strategy(name):
        aliases = {
            "rand1bin": "rand/1/bin",
            "rand/1/bin": "rand/1/bin",
            "currenttobest1bin": "current-to-best/1/bin",
            "current-to-best/1/bin": "current-to-best/1/bin",
        }
        key = str(name).lower()
        if key not in aliases:
            raise ValueError(f"Unknown DE strategy '{name}'; use 'rand/1/bin' or 'current-to-best/1/bin'")
        return aliases[key]
