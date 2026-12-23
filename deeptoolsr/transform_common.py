"""Pieces shared by computeMatrixOperationsR and bigWigOperationsR transform:
the ordered-step argparse action and the --pseudocount expression."""
import argparse
import operator
import re

from deeptoolsr.numeric_validation import float32_finite


class TransformAction(argparse.Action):
    """Record transform operations in their command-line order."""

    def __call__(self, parser, namespace, values, option_string=None):
        pipeline = getattr(namespace, self.dest, None) or []
        pipeline.append((self.const, values))
        setattr(namespace, self.dest, pipeline)


PSEUDOCOUNT_TERMS = ('min-numerator', 'max-numerator', 'min-denominator', 'max-denominator')
_TOKEN = re.compile(r'\s*(?:((?:min|max)-(?:numerator|denominator))'
                    r'|((?:{0}(?:\.(?:{0})?)?|\.{0})(?:e[+-]?{0})?)|([-+*/()]))'.format(r'\d(?:_?\d)*'),
                    re.IGNORECASE)
_BINARY = {'+': operator.add, '-': operator.sub, '*': operator.mul, '/': operator.truediv}


class Pseudocount:
    """A --pseudocount expression: numbers, the data terms in PSEUDOCOUNT_TERMS,
    + - * /, unary signs and parentheses, with the usual precedence. Parsed by a
    small recursive-descent parser (never eval). ``terms`` names the data
    terms used; ``value(terms)`` evaluates them."""

    def __init__(self, text):
        self.text = str(text)
        try:  # every plain number is a literal, as before expressions existed
            self._tree, self.terms = ('number', float32_finite(self.text)), frozenset()
            return
        except argparse.ArgumentTypeError:
            pass
        self._tokens, self._at, self.terms = self._tokenize(), 0, set()
        self._tree = self._sum()
        if self._at != len(self._tokens):
            self._fail('unexpected {!r}'.format(self._tokens[self._at][1]))
        self.terms = frozenset(self.terms)
        if not self.terms:
            self.value({})

    def _fail(self, problem):
        raise ValueError("Invalid --pseudocount '{}': {} (expected numbers, {}, "
                         "+ - * / and parentheses)".format(
                             self.text, problem, ', '.join(PSEUDOCOUNT_TERMS)))

    def _tokenize(self):
        tokens, at, text = [], 0, self.text.rstrip()
        while at < len(text):
            match = _TOKEN.match(text, at)
            if not match:
                self._fail('cannot read {!r}'.format(text[at:].strip()))
            term, number, symbol = match.groups()
            tokens.append(('term', term.lower()) if term else
                          ('number', float(number)) if number else ('symbol', symbol))
            at = match.end()
        return tokens

    def _peek(self):
        return self._tokens[self._at][1] if self._at < len(self._tokens) else None

    def _sum(self):
        node = self._product()
        while self._peek() in ('+', '-'):
            self._at += 1
            node = (self._tokens[self._at - 1][1], node, self._product())
        return node

    def _product(self):
        node = self._factor()
        while self._peek() in ('*', '/'):
            self._at += 1
            node = (self._tokens[self._at - 1][1], node, self._factor())
            if node[0] != '/':
                continue
            try:  # a divisor without data terms is checked now
                divisor = self._evaluate(node[2], {})
            except KeyError:
                divisor = None
            if divisor == 0:
                self._fail('it divides by zero')
        return node

    def _factor(self):
        if self._at >= len(self._tokens):
            self._fail('it ends too early')
        kind, token = self._tokens[self._at]
        self._at += 1
        if token in ('+', '-'):
            return ('*', ('number', -1.0 if token == '-' else 1.0), self._factor())
        if token == '(':
            node = self._sum()
            if self._peek() != ')':
                self._fail("a '(' is not closed")
            self._at += 1
            return node
        if kind == 'term':
            self.terms.add(token)
        elif kind != 'number':
            self._fail('unexpected {!r}'.format(token))
        return (kind, token)

    def _evaluate(self, node, terms):
        if node[0] == 'number':
            return node[1]
        if node[0] == 'term':
            return terms[node[1]]
        left, right = self._evaluate(node[1], terms), self._evaluate(node[2], terms)
        if node[0] == '/' and right == 0:
            raise ValueError("--pseudocount '{}' divides by zero".format(self.text))
        return _BINARY[node[0]](left, right)

    def value(self, terms):
        """The pseudocount for ``terms`` ({term: value}); a finite float32."""
        result = self._evaluate(self._tree, terms)
        try:
            return float32_finite(result)
        except argparse.ArgumentTypeError:
            raise ValueError("--pseudocount '{}' gives {}, not a finite number".format(
                self.text, result))
