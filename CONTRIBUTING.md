# Contributing

Thank you for wanting to help with Piquito. Please read this before you
open a pull request.

## How Piquito is made

Much of Piquito's code is written with AI coding tools. People decide what
Piquito does, design it, and review everything that goes in.

## Scope

Piquito's scope is deliberately narrow: it aims to do a few things well,
not to support everything. Bug fixes and small improvements are welcome as
pull requests. For a new feature, or any large change nobody asked for,
please open an issue first, so that we can agree it belongs in Piquito
before you spend time building it.

## Correctness

A transcript has to be right before it is fast. A change that alters what a
model writes, such as a faster kernel, a different rounding or new
numerics, has to show by measurement that it does no measurable harm.
libpiquito's [CLAUDE.md](https://github.com/peterheb/libpiquito/blob/main/CLAUDE.md)
says how ("What decides a change" and "Measuring"), and its
[AGENT_NOTES.md](https://github.com/peterheb/libpiquito/blob/main/AGENT_NOTES.md)
has the measurements behind today's choices. Put your measurements in the
pull request.

## AI-assisted contributions

Contributions written with AI are welcome on the same terms as any other:
you understand the change, it is no bigger than it needs to be, and the
pull request explains what it does, why, and how you checked it. Please
respect the maintainer's time. A huge change that is hard to follow and
arrives with no explanation will get as much effort in review as went into
explaining it, and will be closed.

## Before you open a pull request

- Run the repository's checks and its formatter. Its README or
  AGENT_NOTES.md says which.
- Keep one change to one pull request.
- Your contribution is licensed under the repository's MIT license.
