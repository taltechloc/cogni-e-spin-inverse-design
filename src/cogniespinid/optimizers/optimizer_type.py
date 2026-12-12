# optimizers/optimizer_type.py
from enum import Enum

from cogniespinid.optimizers.bayesian_optimizer import BayesianOptimizer
from cogniespinid.optimizers.differential_evolution_optimizer import DifferentialEvolutionOptimizer
from cogniespinid.optimizers.genetic_algorithm_optimizer import GeneticAlgorithmOptimizer
from cogniespinid.optimizers.grid_search_optimizer import GridSearchOptimizer
from cogniespinid.optimizers.particle_swarm_optimizer import ParticleSwarmOptimizer
from cogniespinid.optimizers.random_search_optimizer import RandomSearchOptimizer
from cogniespinid.optimizers.simulated_annealing_optimizer import SimulatedAnnealingOptimizer


class OptimizerTypeError(Exception):
    pass


class OptimizerType(Enum):
    PSO = "PSO"
    RANDOM_SEARCH = "RANDOM_SEARCH"
    GA = "GA"
    GRID_SEARCH = "GRID_SEARCH"
    SA = "SA"
    BO = "BO"
    DE = "DE"


    def create(self, **kwargs):
        if self is OptimizerType.PSO:
            return ParticleSwarmOptimizer(**kwargs)
        elif self is OptimizerType.RANDOM_SEARCH:
            return RandomSearchOptimizer(**kwargs)
        elif self is OptimizerType.GA:
            return GeneticAlgorithmOptimizer(**kwargs)
        elif self is OptimizerType.GRID_SEARCH:
            return GridSearchOptimizer(**kwargs)
        elif self is OptimizerType.SA:
            return SimulatedAnnealingOptimizer(**kwargs)
        elif self is OptimizerType.BO:
            return BayesianOptimizer(**kwargs)
        elif self is OptimizerType.DE:
            return DifferentialEvolutionOptimizer(**kwargs)
        else:
            raise OptimizerTypeError("Unknown optimizer type: " + str(self))
