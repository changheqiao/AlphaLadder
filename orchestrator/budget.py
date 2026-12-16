"""Persist trial reservations across independent launcher processes."""
from contextlib import closing
from decimal import Decimal, ROUND_CEILING
import sqlite3


def micros(amount):
    return int((Decimal(str(amount)) * 1_000_000).to_integral_value(rounding=ROUND_CEILING))


def allocate(total, count):
    """Divide the CLI budget in whole cents, never rounding the total upward."""
    cents = int(Decimal(str(total)) * 100)
    base, rest = divmod(cents, count)
    return [(base + (i < rest)) / 100 for i in range(count)]


class BudgetBook:
    def __init__(self, path, cap=200):
        self.path, self.cap = path, micros(cap)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "create table if not exists trials (trial text primary key, reserved integer not null, actual integer)"
            )

    @staticmethod
    def used(connection):
        return connection.execute("select coalesce(sum(coalesce(actual, reserved)), 0) from trials").fetchone()[0]

    def available_usd(self):
        with closing(sqlite3.connect(self.path)) as connection:
            return max(0, self.cap - self.used(connection)) / 1e6

    def reserve(self, trial, budget):
        amount = micros(budget)
        if amount < 0:
            raise ValueError("Trial budget cannot be negative")
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("begin immediate")
            if self.used(connection) + amount > self.cap:
                raise ValueError("Trial reservation would exceed the project budget cap")
            connection.execute("insert into trials values (?, ?, null)", (trial, amount))

    def settle(self, trial, spend):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            result = connection.execute(
                "update trials set actual = ? where trial = ? and actual is null",
                (micros(spend), trial),
            )
            if result.rowcount != 1:
                raise ValueError("Trial reservation is missing or already settled")
