""" separates recoverable solver failures from invalid model setups """


class ModelFailure(RuntimeError):
    """ a recoverable physical or numerical failure at one sampled point """


# External engines historically report numerical failures as RuntimeError.
NUMERICAL_ERRORS = (ArithmeticError, RuntimeError)
