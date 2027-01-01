import Lean.Environment

/-!
# The names of the constants of compiled modules

`scripts/verification/lean_kernels.py` runs this program with `lean --run` on the directories of the compiled modules
of this repository. It prints the name of each constant, one on each line. The program reads the `.olean` files alone,
in a process of its own, so no code of the proofs runs in it, and it does not load Mathlib.

It leaves out a constant that is `partial` or `unsafe`. Lean makes such a constant to run a program, the kernel lets no
theorem use one, and some of the kernels refuse to read one.
-/

open Lean

/-- Print the name of each constant of each compiled module below the directories. -/
def main (directories : List String) : IO Unit := do
  for directory in directories do
    for path in ← System.FilePath.walkDir directory do
      if path.extension == some "olean" then
        let (data, _) ← readModuleData path
        for constant in data.constants do
          unless constant.isPartial || constant.isUnsafe do
            IO.println constant.name
