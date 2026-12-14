"""Interval-search optimization (optimization_method = 'interval_search_optimization'): optimizes a rule's quantitative
conditions by exhaustive search over quantile intervals, keeping the interval with the best Gini split and dropping
conditions whose best split is not statistically significant. Developed as local_quantitative_optimization_v7; the earlier
experimental versions are in lyra_project.py."""

from functools import lru_cache
from scipy.stats import chi2


def training_arrays(heros, np):
    """return the training features as a float matrix (missing values as nan) and the class outcomes as integer codes
    (indexes into heros.env.classes). Built once per training run and cached on heros.env."""

    if getattr(heros.env, 'lqo_arrays', None) is None:
        X = np.array([[np.nan if value is None else value for value in row] for row in heros.env.train_data[0]], dtype=np.float64)
        class_index = {outcome: i for i, outcome in enumerate(heros.env.classes)}
        class_codes = np.array([class_index[outcome] for outcome in heros.env.train_data[1]], dtype=np.int64)
        heros.env.lqo_arrays = (X, class_codes)

    return heros.env.lqo_arrays


def condition_mask(feat, condition, X, heros):
    """boolean mask of training instances matching one rule condition (missing values never match)"""

    column = X[:, feat]
    if heros.env.feat_types[feat]:  # categorical
        return column == condition
    return (column >= condition[0]) & (column <= condition[1])  # comparisons with nan are False


def rule_match_mask(rule, X, heros, np, excluded_feature=None):
    """boolean mask of training instances matching every rule condition except excluded_feature"""

    mask = np.ones(X.shape[0], dtype=bool)
    for feat, condition in zip(rule.condition_indexes, rule.condition_values):
        if feat != excluded_feature:
            mask &= condition_mask(feat, condition, X, heros)
    return mask


def resolve_grid_resolution(grid_resolution, num_instances):
    """bin count from grid_resolution: an integer is used as is, a float in (0, 1) is a fraction of the number of training
    instances (rounded, at least 2 bins)"""

    if isinstance(grid_resolution, float):
        return max(2, int(round(grid_resolution * num_instances)))
    return grid_resolution


def quantile_cut_points(heros, np, grid_resolution):
    """return {feature index: sorted array of cut points} for every quantitative feature, where the cut points split the
    feature's training values (missing values left out) into grid_resolution quantile bins, e.g. grid_resolution = 10 gives the
    10th, 20th, ..., 90th percentiles. grid_resolution may also be a float in (0, 1), a fraction of the number of training
    instances (see resolve_grid_resolution). Duplicate cut points (from tied values) are merged. Built once per training run
    and cached on heros.env."""

    cache = getattr(heros.env, 'lqo_cut_points', None)
    if cache is None or cache[0] != grid_resolution:
        X, _ = training_arrays(heros, np)
        num_bins = resolve_grid_resolution(grid_resolution, X.shape[0])
        heros.env.lqo_num_bins = num_bins
        probabilities = np.arange(1, num_bins) / num_bins
        cut_points = {}
        for feat in range(X.shape[1]):
            if heros.env.feat_types[feat] == 0:  # quantitative
                column = X[:, feat]
                column = column[~np.isnan(column)]
                cut_points[feat] = np.unique(np.quantile(column, probabilities)) if column.size > 0 else np.array([])
        heros.env.lqo_cut_points = (grid_resolution, cut_points)

    return heros.env.lqo_cut_points[1]


@lru_cache(maxsize=None)
def chi_square_critical_value(alpha, degrees_of_freedom):
    """chi-square statistic needed for significance at level alpha (upper tail)"""

    return chi2.isf(alpha, degrees_of_freedom)


def interval_search_optimization(rule, target_state, heros, random, np, target_outcome=None, max_passes=5):
    """repeat interval_search_pass over the rule's quantitative conditions until a full pass leaves the rule unchanged (or for
    max_passes passes), so each condition is judged against the final state of the others. Without this, a condition
    optimized early in a pass can become redundant once a later condition is tightened, and would never be re-tested."""

    for _ in range(max_passes):

        # copy the conditions so in-place updates during the pass can be detected
        previous_indexes = list(rule.condition_indexes)
        previous_values = [list(value) if isinstance(value, list) else value for value in rule.condition_values]

        rule = interval_search_pass(rule, target_state, heros, random, np, target_outcome)

        # stop once the conditions have converged
        if rule.condition_indexes == previous_indexes and rule.condition_values == previous_values:
            break

    return rule


def interval_search_pass(rule, target_state, heros, random, np, target_outcome=None):
    """one pass of interval_search_optimization: optimize each quantitative condition by exhaustive search over quantile
    intervals. For each quantitative feature (in random order), the candidate bounds are -inf, the feature's quantile cut points (see quantile_cut_points, number of
    bins set by heros.grid_resolution) and +inf. Every [lower, upper] pair with lower < upper splits the training instances
    that match the rest of the rule (and have a value for the feature) into inside and outside the interval, and the
    interval with the lowest weighted Gini impurity of that split replaces the condition (rule fitness and the pareto front
    are not used). Ties go to the interval matching more instances (the more general one), then the lower interval.
    Only intervals containing at least heros.min_interval_instances of those instances are candidates. The best interval is
    kept only if its inside/outside split is significant: Pearson chi-square test of the inside/outside x class table at
    heros.significance_alpha, Bonferroni corrected for the number of candidate intervals. If it is not significant, or no
    interval is large enough, the condition is dropped, even if it is the rule's last condition (the caller then discards
    the rule, since a rule with no conditions matches every instance).
    For rules born by covering or evolution (target_state given) only intervals containing the current instance's value are
    candidates, so the rule still matches the current instance; a feature whose value is missing in the current instance is
    left as it is. target_outcome is unused (kept so this is called like the optimizers in lyra_project.py). Class outcomes only."""

    if heros.outcome_type != 'class':
        raise ValueError("interval_search_optimization supports class outcomes only")

    # identify quantitative features in the rule
    quant_features = [feat for feat in rule.condition_indexes if heros.env.feat_types[feat] == 0]

    # return the rule if there are no features to optimize
    if len(quant_features) == 0:
        return rule

    X, class_codes = training_arrays(heros, np)
    cut_points = quantile_cut_points(heros, np, getattr(heros, 'grid_resolution', 10))
    num_classes = len(heros.env.classes)
    significance_alpha = getattr(heros, 'significance_alpha', 0.05)
    min_interval_instances = max(1, getattr(heros, 'min_interval_instances', 10))

    # loop through each quantitative feature in the rule
    while len(quant_features) > 0:

        # randomly select a feature to optimize
        selected_feature = random.choice(quant_features)
        quant_features.remove(selected_feature)
        condition_position = rule.condition_indexes.index(selected_feature)

        # rules born by covering or evolution must keep matching the current instance
        target_value = None
        if target_state is not None:
            target_value = target_state[selected_feature]
            if target_value is None:  # missing value: no interval to require, leave the condition as it is
                continue

        # feature values and classes of the instances matching the rest of the rule (missing values never match a condition)
        others_mask = rule_match_mask(rule, X, heros, np, excluded_feature=selected_feature)
        values = X[others_mask, selected_feature]
        codes = class_codes[others_mask]
        present = ~np.isnan(values)
        values = values[present]
        codes = codes[present]

        # skip if no training instances match the rest of the rule
        if values.size == 0:
            continue

        # candidate interval bounds
        bounds = np.concatenate(([-np.inf], cut_points[selected_feature], [np.inf]))

        # cumulative per-class counts over the sorted values: cumulative[k] = class counts of the k smallest values
        order = np.argsort(values, kind='stable')
        values = values[order]
        one_hot = np.eye(num_classes, dtype=np.int64)[codes[order]]
        cumulative = np.vstack((np.zeros((1, num_classes), dtype=np.int64), np.cumsum(one_hot, axis=0)))

        # class counts of values <= each bound and < each bound, so the counts in [bounds[i], bounds[j]] are
        # at_or_below[j] - below[i] (both ends inclusive, as in condition matching)
        at_or_below = cumulative[np.searchsorted(values, bounds, side='right')]
        below = cumulative[np.searchsorted(values, bounds, side='left')]

        # every [lower, upper] interval (lower index i < upper index j, ordered by i then j)
        lower_index, upper_index = np.triu_indices(len(bounds), k=1)
        if target_value is not None:
            # keep only intervals containing the current instance's value
            contains_target = (bounds[lower_index] <= target_value) & (bounds[upper_index] >= target_value)
            lower_index = lower_index[contains_target]
            upper_index = upper_index[contains_target]

        # per-class counts inside and outside each interval
        inside = at_or_below[upper_index] - below[lower_index]
        outside = cumulative[-1] - inside
        inside_n = inside.sum(axis=1)
        outside_n = outside.sum(axis=1)

        # minimizing weighted Gini impurity is the same as maximizing sum(inside^2)/inside_n + sum(outside^2)/outside_n
        # (an empty side adds nothing); intervals matching fewer than min_interval_instances instances are not candidates
        valid = inside_n >= min_interval_instances
        with np.errstate(divide='ignore', invalid='ignore'):
            score = np.where(valid, (inside ** 2).sum(axis=1) / inside_n, -np.inf) \
                  + np.where(outside_n > 0, (outside ** 2).sum(axis=1) / outside_n, 0.0)

        # is the best interval's split significant? Pearson chi-square test of the inside/outside x class table, with a
        # Bonferroni correction for the number of candidate intervals tried
        significant = False
        if valid.any():
            # best score, ties to the interval matching more instances, then the first (lowest) interval
            tied = np.flatnonzero(score == score.max())
            best = tied[inside_n[tied] == inside_n[tied].max()][0]
            if significance_alpha >= 1:  # test disabled: always keep the best interval
                significant = True
            elif outside_n[best] > 0:  # an interval holding every instance does not split them
                observed = np.vstack((inside[best], outside[best])).astype(np.float64)
                observed = observed[:, cumulative[-1] > 0]  # classes present among the matched instances
                degrees_of_freedom = observed.shape[1] - 1  # 0 if the matched instances are all one class
                if degrees_of_freedom > 0:
                    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / values.size
                    chi_square = ((observed - expected) ** 2 / expected).sum()
                    significant = chi_square >= chi_square_critical_value(significance_alpha / int(valid.sum()), degrees_of_freedom)

        # drop the condition if no interval is large enough or the best split is not significant, even if it is the rule's
        # last condition: a rule left with no conditions is discarded by the caller (covering, GA, tree initialization)
        if not significant:
            rule.condition_indexes.pop(condition_position)
            rule.condition_values.pop(condition_position)
            continue

        # update the condition for the selected feature
        rule.condition_values[condition_position] = [float(bounds[lower_index[best]]), float(bounds[upper_index[best]])]

    return rule
