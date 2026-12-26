/*
 * File:            RegressionLossFunction.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

/**
 * Interface for a simple loss function for regression.
 *
 * @author  Justin Basilico
 * @since   4.1.0
 */
public interface RegressionLossFunction
{
    /**
     * Evaluates the loss of a given prediction compared to an actual value.
     *
     * @param   prediction
     *      The predicted value.
     * @param   actual
     *      The actual value.
     * @return
     *      The loss value between prediction and actual.
     * @since 4.1.0
     */
    public double evaluate(
        final double prediction,
        final double actual);

    /**
     * Differentiates the loss with respect to the prediction.
     *
     * @param prediction The predicted value.
     * @param actual The observed value.
     * @return The prediction derivative or a subgradient at a corner.
     * @since 4.1.0
     */
    public double differentiate(
        final double prediction,
        final double actual);
}
