"""The texts that tell an agent how to work with the tools of the MCP server."""

SERVER_INSTRUCTIONS = (
    "This server gives you a fitted Explainable Boosting Machine (EBM), a model that is a sum of one graph per feature."
    " Start with get_model_summary and list_features. Read a graph with get_graph, or look at it with"
    " get_graph_image if you read images. Explain one prediction with"
    " explain_prediction. Answer a question about a group of rows with get_row_counts. Every result of these tools is"
    " exact and comes from the model, not from a language model."
    " When the person wants a plan to change a prediction, ask which features they cannot change and which changes"
    " are hard, and pass them to explain_prediction as immutable, allowed and difficulty."
    " You can also edit the model so that it meets a business requirement of the person. An edit changes real"
    " predictions, so apply only what the person asked for. Work in this order: read the graph with get_graph and"
    " list_bins, call preview_edit, read the report and the effect on the data, call apply_edit with the reason, and"
    " tell the person what changed. If the person states business constraints, call check_constraints first: each"
    " violation comes with an edit that repairs it. The server edits a copy and never changes the model file. If the"
    " server has save_model, call it only when the person wants the edited model saved."
)

EDIT_WORKFLOW = (
    "Working order: read the graph (get_graph, list_bins), call preview_edit, read the report and the effect on the"
    " data, call apply_edit with the reason, and tell the person what changed. An edit changes real predictions, so"
    " apply only what the person asked for. If several edits meet the requirement, propose the one that changes the"
    " fewest scores. A direct edit does not re-centre the graph: the report shows the shift of the weighted mean of"
    " the graph, and the edit Recenter moves that mean into the intercept with no change of any prediction."
    " A multiclass model has one score per class in each bin, so its edits take class_label: the class to change, or"
    " null for every class. Only the differences between the classes change a probability: an edit of one class"
    " also changes the probabilities of the other classes, and the same shift of every class changes none."
    " An edit of a feature changes its main effect only, and the report names the pair terms that still use the"
    " feature. To change a pair term, use ShiftCells, SetCells, ScalePairTerm, ZeroPairTerm or PurifyPairTerm, and read"
    " the bins of its rows and columns with list_bins(term). PurifyPairTerm moves the means of the term into the main"
    " effects and changes no prediction."
)

CONSTRAINT_WORKFLOW = (
    "Find the business constraints that the model breaks. The check reads the model and changes nothing. Each"
    " violation names the bins that break the constraint, the largest excess, and the repair: an edit object that"
    " preview_edit and apply_edit take as it is. Preview a repair and read its effect on the data before you apply"
    " it, because a repair changes real predictions. A repair of one constraint can break another one, so call"
    " check_constraints again after each repair. A constraint other than Unused reads the main effect of the feature"
    " only, and a pair term can still change the effect of the feature. A difference at or below the tolerance is not"
    " a violation. For a multiclass model, class_label names the class that must meet the constraint, or null for"
    " every class."
)
