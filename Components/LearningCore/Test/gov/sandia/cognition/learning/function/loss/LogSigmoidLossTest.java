/*
 * File:            LogSigmoidLossTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2026 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import org.junit.Test;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * Tests {@link LogSigmoidLoss}.
 *
 * @since 4.1.0
 */
public class LogSigmoidLossTest
{
    /** Checks loss values and derivatives with respect to the prediction. */
    @Test
    public void testPredictionGradient()
    {
        final LogSigmoidLoss loss = LogSigmoidLoss.getInstance();
        assertEquals(1000.0, loss.evaluate(-1000.0, true), 0.0);
        assertTrue(loss.evaluate(-40.0, false) > 0.0);
        assertEquals(0.0, loss.evaluate(Double.POSITIVE_INFINITY, true), 0.0);
        assertTrue(Double.isNaN(loss.evaluate(Double.NaN, false)));
        LossTestUtil.checkPredictionGradient(loss, 0.3, true, 1e-6, 1e-9);
        LossTestUtil.checkPredictionGradient(loss, 0.7, false, 1e-6, 1e-9);
    }
}
