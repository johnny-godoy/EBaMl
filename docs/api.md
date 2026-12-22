---
description: "The public names of ebaml: the functions that describe graphs and models, explain a prediction and edit a model, with their options and errors."
---

# API reference

This page lists every public name of `ebaml`. Import each one from `ebaml`, for example `from ebaml import describe_ebm`.
The page [Stability](stability.md) says what the public API covers. The page [MCP server](mcp.md) describes the tools of
the MCP server.

## Describing graphs and models

::: ebaml.describe_ebm

::: ebaml.describe_graph

::: ebaml.describe_pair_graph

::: ebaml.explain_instance

::: ebaml.propose_difficulties

::: ebaml.DescribeEBMRequest

::: ebaml.DescribeGraphRequest

::: ebaml.DescribePairGraphRequest

::: ebaml.ExplainInstanceRequest

::: ebaml.ProposeDifficultiesRequest

## Describing graphs and models in an event loop

::: ebaml.describe_ebm_async

::: ebaml.describe_graph_async

::: ebaml.describe_pair_graph_async

::: ebaml.explain_instance_async

::: ebaml.propose_difficulties_async

## Results of the LLM calls

::: ebaml.EBMDescription

::: ebaml.TermFailure

::: ebaml.LocalExplanation

::: ebaml.DifficultyProposal

::: ebaml.FeatureDifficulty

## Options of the LLM calls

::: ebaml.GraphOptions

::: ebaml.ModelOptions

::: ebaml.PromptOptions

## Token budget

::: ebaml.check_token_budget

::: ebaml.TokenEstimator

::: ebaml.TokenLearner

## Graphs

::: ebaml.EBMGraph

::: ebaml.GraphSeries

::: ebaml.PairAxis

::: ebaml.PairGraph

::: ebaml.PairTextOptions

## Images of the graphs

::: ebaml.graph_figure

::: ebaml.graph_png

::: ebaml.graph_svg

::: ebaml.pair_graph_figure

::: ebaml.pair_graph_png

::: ebaml.pair_graph_svg

::: ebaml.GraphImageOptions

::: ebaml.PairImageOptions

## Kinds of models and structure of the terms

::: ebaml.model_kind

::: ebaml.BinaryClassifier

::: ebaml.ModelKind

::: ebaml.MulticlassClassifier

::: ebaml.Regressor

::: ebaml.model_structure

::: ebaml.Additive

::: ebaml.ModelStructure

::: ebaml.Pairwise

## Local explanations

::: ebaml.compute_local_facts

::: ebaml.Change

::: ebaml.CompletionStep

::: ebaml.Contribution

::: ebaml.Counterfactual

::: ebaml.LocalFacts

::: ebaml.LocalOptions

::: ebaml.Prediction

::: ebaml.SufficientReason

::: ebaml.MinimalityStatus

::: ebaml.OutputKind

::: ebaml.Decision

::: ebaml.Interval

::: ebaml.Threshold

## Audiences and text of the local explanations

::: ebaml.likelihood_word

::: ebaml.points_towards

::: ebaml.resolve_audience

::: ebaml.round_value

::: ebaml.sample_size_word

::: ebaml.strength_word

::: ebaml.Audience

::: ebaml.DataScientist

::: ebaml.Layperson

::: ebaml.facts_to_texts

::: ebaml.FactTexts

## Recourse

::: ebaml.Levels

::: ebaml.RangeMatch

::: ebaml.RecourseOptions

::: ebaml.ValueRange

::: ebaml.CostStrategy

::: ebaml.DataCost

::: ebaml.Difficulty

::: ebaml.DIFFICULTY_MULTIPLIERS

::: ebaml.ScaledCost

::: ebaml.UnitCost

::: ebaml.UserCost

## Solvers of the local explanations

::: ebaml.CoveringSolver

::: ebaml.GreedyCover

::: ebaml.LocalSearchCover

::: ebaml.MipCover

::: ebaml.Choice

::: ebaml.Cover

::: ebaml.CoveringProblem

## Solver backends

::: ebaml.CoveringModel

::: ebaml.MipBackend

::: ebaml.ModelResult

::: ebaml.ModelStatus

::: ebaml.SolveSettings

::: ebaml.Stop

::: ebaml.BinaryProgram

::: ebaml.LinearConstraint

::: ebaml.ProgramBackend

::: ebaml.ProgramResult

::: ebaml.OrToolsBackend

::: ebaml.OrToolsSolver

## Editing a model

::: ebaml.EditSession

::: ebaml.RevisionInfo

::: ebaml.EditEntry

::: ebaml.HistoryEntry

::: ebaml.HistoryKind

::: ebaml.HistoryRow

::: ebaml.SaveEntry

::: ebaml.BinChange

::: ebaml.ClassShift

::: ebaml.EditReport

## Edits

::: ebaml.Align

::: ebaml.AlignTarget

::: ebaml.AssignScores

::: ebaml.Clip

::: ebaml.Edit

::: ebaml.FitLine

::: ebaml.Interpolate

::: ebaml.LimitSteps

::: ebaml.Monotonize

::: ebaml.Recenter

::: ebaml.RemoveFeature

::: ebaml.RemoveTerms

::: ebaml.Scale

::: ebaml.SetScores

::: ebaml.Shift

::: ebaml.ZeroTerm

::: ebaml.ExtendRange

::: ebaml.Rebin

::: ebaml.SplitBin

::: ebaml.PurifyPairTerm

::: ebaml.ScalePairTerm

::: ebaml.SetCells

::: ebaml.ShiftCells

::: ebaml.ZeroPairTerm

## Selections

::: ebaml.Bins

::: ebaml.Categories

::: ebaml.EveryBin

::: ebaml.MissingBin

::: ebaml.Selection

::: ebaml.UnseenBin

::: ebaml.ValueInterval

::: ebaml.WholeGraph

## Constraints of a model

::: ebaml.check_constraints

::: ebaml.Bounded

::: ebaml.Constraint

::: ebaml.FixedScore

::: ebaml.MaxStep

::: ebaml.Monotone

::: ebaml.Unused

::: ebaml.Violation

## Effect of an edit

::: ebaml.affected_profile

::: ebaml.edit_effect

::: ebaml.AffectedProfile

::: ebaml.ClassifierMetrics

::: ebaml.ConfusionMatrix

::: ebaml.EditEffect

::: ebaml.FeatureProfile

::: ebaml.MulticlassMetrics

::: ebaml.RegressorMetrics

::: ebaml.ScopeMetrics

::: ebaml.Subgroup

::: ebaml.ClassChange

::: ebaml.RowChanges

## GAM Changer files

::: ebaml.apply_gamchanger

::: ebaml.load_gamchanger

::: ebaml.GamChangerCommit

::: ebaml.save_gamchanger

::: ebaml.GamChangerExport

## Settings

::: ebaml.read_settings

::: ebaml.LogFormat

::: ebaml.LogLevel

::: ebaml.RuntimeTypeChecks

::: ebaml.Settings

::: ebaml.UnprovenInputs

## Types

::: ebaml.Direction

::: ebaml.FeatureType

::: ebaml.GraphMode

::: ebaml.JSONObject

::: ebaml.MonotoneDirection

::: ebaml.Normalization

::: ebaml.RenderTiming

::: ebaml.VisionFallback

## Exceptions

::: ebaml.APIKeyRejectedError

::: ebaml.DataFileError

::: ebaml.EBaMlError

::: ebaml.EBMGraphError

::: ebaml.EBMGraphShapeError

::: ebaml.EBMGraphSimplificationError

::: ebaml.EBMGraphTokenLimitError

::: ebaml.EditError

::: ebaml.GraphTextError

::: ebaml.HistoryError

::: ebaml.InvalidInstanceError

::: ebaml.InvalidOptionError

::: ebaml.InvalidSettingError

::: ebaml.LLMReplyError

::: ebaml.LLMRequestError

::: ebaml.MissingAPIKeyError

::: ebaml.MissingExtraError

::: ebaml.OptionRangeError

::: ebaml.ProviderUnreachableError

::: ebaml.RateLimitedError

::: ebaml.RecourseOptionError

::: ebaml.SDKUnavailableError

::: ebaml.SearchLimitError

::: ebaml.SelectionError

::: ebaml.StaleRevisionError

::: ebaml.TokenFitError

::: ebaml.UnprovenInputWarning

::: ebaml.UnreviewedEditError

::: ebaml.UnsupportedModelError

::: ebaml.VisionFallbackWarning

::: ebaml.VisionUnsupportedError

## Version

::: ebaml.__version__
