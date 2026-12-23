"""Errors whose text is written for the user. Anything else is a bug: it is logged and shown as such."""


class UserError(ValueError):
    pass
