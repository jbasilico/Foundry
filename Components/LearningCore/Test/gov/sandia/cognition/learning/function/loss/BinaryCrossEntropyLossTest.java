/*
 * File:            BinaryCrossEntropyLossTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2026 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import org.junit.Test;
import static org.junit.Assert.assertEquals;

/**
 * Tests {@link BinaryCrossEntropyLoss}.
 *
 * @since 4.1.0
 */
public class BinaryCrossEntropyLossTest
{
    /** Checks loss values and derivatives with respect to the prediction. */
    @Test
    public void testPredictionGradient()
    {
        final BinaryCrossEntropyLoss loss = BinaryCrossEntropyLoss.getInstance();
        assertEquals(0.0, loss.evaluate(0.0, false), 0.0);
        assertEquals(0.0, loss.evaluate(1.0, true), 0.0);
        assertEquals(1.0, loss.differentiate(0.0, false), 0.0);
        assertEquals(-1.0, loss.differentiate(1.0, true), 0.0);
        assertEquals(Double.POSITIVE_INFINITY, loss.evaluate(0.0, true), 0.0);
        assertEquals(Double.POSITIVE_INFINITY, loss.evaluate(1.0, false), 0.0);
        LossTestUtil.checkPredictionGradient(loss, 0.3, true, 1e-6, 1e-9);
        LossTestUtil.checkPredictionGradient(loss, 0.7, false, 1e-6, 1e-9);
        LossTestUtil.checkPredictionGradient(loss, 0.7, 0.2, 1e-6, 1e-9);
    }
}
