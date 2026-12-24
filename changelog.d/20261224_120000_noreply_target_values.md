### Fixed

- The counterfactual in words names the new value of each change, such as "from 59 to just below 61.5". The guidance of `Layperson` allowed only the values that the person has, so the LLM often wrote "lower the glucose from 138" and left out how far.
- The tool `explain_prediction` of `ebaml-mcp` tells the agent what a missing sufficient reason means: no set holds at the asked confidence, and `confidence_level=0` asks for a set of the model as fitted. An agent could report that no set exists at all.
