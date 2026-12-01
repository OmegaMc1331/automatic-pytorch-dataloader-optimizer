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
