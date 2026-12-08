# AGENTS.md / CLAUDE.md

This is a Rust-Python hybrid project that implements fast Total Least Squares (TLS) regression using a Rust backend (PyO3) with Python bindings.

## Language Convention

This project may be released publicly. All of the following must be written in **English**:

- Commit messages
- Code comments
- Documentation (including `AGENTS.md`, `README.md`, etc.)
- Test names
- Error messages

## Project Structure

- `src/` — Rust backend (`regression/` holds the TLS implementation).
- `src-py/rustgression/` — Python package: re-exports the Rust extension and ships type stubs (`__init__.pyi`).
- `tests-py/` — Python tests (`integration/`, `e2e/`); Rust unit tests live alongside the Rust sources and run with `cargo test`.
- `examples/` — runnable example scripts (`just run-examples`).
- `scripts/` — version update/check scripts.
- `docs/` — API documentation and design records.

When a change affects the public API, update `docs/api.md` and `src-py/rustgression/__init__.pyi` in the same PR.

## Before Starting Development

Before making changes, read `CONTRIBUTING.md` and run `just --list` to learn the commands this project uses for setup, formatting, linting, building, and testing. Use those commands rather than reaching for ad-hoc equivalents.

The Rust extension must be built (`just build`) before running Python tests or importing the package, and rebuilt whenever Rust sources change. `just test` does this automatically.

### Rust Coverage

```bash
# Install cargo-llvm-cov (first time only)
cargo install cargo-llvm-cov

# Generate coverage report (HTML)
cargo llvm-cov --html

# Generate coverage report (lcov format)
cargo llvm-cov --lcov --output-path lcov.info
```

## Development Philosophy

### Red/Green TDD (Detroit school)

- Red → Green → Refactor cycle strictly followed
- Use real objects; mocks are only permitted at external boundaries (file system, external API, network)
- Write tests BEFORE implementation; run tests AFTER implementation
- Discuss coverage targets with the user before starting implementation

### Domain Object Design

- Rich domain objects: pair data and logic in the same type
- Prefer immutability; avoid mutable state unless necessary
- Distinguish entities (identity-based) from value objects (value-based)
- Enforce layer boundaries through abstract types; no direct dependency on concrete implementations

### Evergreen Tests

- Test names describe WHAT business rule is being verified, not HOW
- Error messages describe a concrete operation or state, not the name of the function that produced them
- Test code serves as living documentation of the system's behavior

### Code Comments

- Do NOT write code comments unless explicitly permitted by the user
- Docstrings on public APIs are exempt from this rule and are allowed
- Let the code speak for itself; let tests document the behavior
- Code = How, Tests = What, Commit messages = Why

## Git Conventions

- Follow [Conventional Commits](https://www.conventionalcommits.org/); see the [Commit format](CONTRIBUTING.md#commit-format) section of `CONTRIBUTING.md`.

### Types

| Type | Description |
| :--- | :--- |
| `feat` | New feature |
| `fix` | Bug fix |
| `docs` | Documentation only |
| `style` | Code style (formatting, whitespace) |
| `refactor` | Code change that is neither a fix nor a feature |
| `tidy` | Small, safe cleanup (< 2 min; no behavior change) |
| `test` | Adding or updating tests |
| `chore` | Build process, tooling, or config changes |
| `ci` | CI/CD pipeline changes (GitHub Actions, workflows) |
| `perf` | Performance improvement |

### Scopes

Use `rust` or `python` when the change targets a specific layer; omit for project-wide changes. Keep Rust and Python changes in separate commits unless they form a single cohesive unit.

### Type vs. Scope Precedence

The type vocabulary above mixes two axes: an **impact axis** (`feat`, `fix`, `perf`, `refactor` — the SemVer-relevant effect of a change) and a **domain axis** (`docs`, `style`, `test`, `chore`, `ci`, `tidy` — a layer with no runtime/SemVer effect). When a change is fully contained within a domain, use that domain as `type` (e.g. `docs: fix typo`); do not use it as `scope` on an impact-axis type (avoid `fix(docs): ...`). `scope` sub-divides whatever `type` already established (e.g. `feat(rust)`); it is not a substitute classification axis. This also matches how release automation typically bumps versions from `type` alone, without inspecting `scope`.
