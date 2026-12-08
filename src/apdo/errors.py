class ApdoError(Exception):
    pass


class ConfigurationError(ApdoError, ValueError):
    pass


class DatasetError(ApdoError, ValueError):
    pass


class BenchmarkError(ApdoError, RuntimeError):
    pass


class MemoryLimitExceeded(BenchmarkError):
    pass


class FingerprintError(ApdoError, ValueError):
    pass


class BudgetExhausted(ApdoError, RuntimeError):
    pass


class IntegrationError(ApdoError):
    pass


class IntegrationUnavailableError(IntegrationError, ImportError):
    pass


class UnsupportedIntegrationError(IntegrationError, ValueError):
    pass


class DistributedError(ApdoError, RuntimeError):
    pass


class DistributedTopologyError(DistributedError, ValueError):
    pass


class DistributedCollectiveError(DistributedError):
    pass


class DistributedFatalError(DistributedError):
    pass


class DistributedConsensusError(DistributedError):
    pass


class DistributedContractError(DistributedConsensusError):
    pass


class DistributedCoordinatorError(DistributedError):
    pass


class DistributedTrainingError(DistributedError):
    pass


class DistributedTrialSpecError(DistributedError):
    pass
