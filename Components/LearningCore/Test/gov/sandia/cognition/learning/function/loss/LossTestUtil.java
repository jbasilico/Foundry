/*
 * File:            LossTestUtil.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import static org.junit.Assert.assertEquals;

/**
 * Checks loss gradients.
 *
 * @author Justin Basilico
 * @since 4.1.0
 */
final class LossTestUtil
{

    /** Checks the prediction derivative by central differences. */
    static void checkPredictionGradient(
        final RegressionLossFunction function,
        final double prediction,
        final double actual,
        final double epsilon,
        final double effectiveZero)
    {
        final double y1 = function.evaluate(prediction + epsilon, actual);
        final double y2 = function.evaluate(prediction - epsilon, actual);
        final double expected = (y1 - y2) / (2.0 * epsilon);
        final double derivative = function.differentiate(prediction, actual);
        assertEquals(expected, derivative, effectiveZero);
    }

}
