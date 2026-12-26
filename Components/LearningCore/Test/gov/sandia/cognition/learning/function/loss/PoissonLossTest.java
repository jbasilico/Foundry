/*
 * File:            PoissonLossTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2026 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import org.junit.Test;
import static org.junit.Assert.assertEquals;

/**
 * Tests {@link PoissonLoss}.
 *
 * @since 4.1.0
 */
public class PoissonLossTest
{
    /** Checks loss values and derivatives with respect to the prediction. */
    @Test
    public void testPredictionGradient()
    {
        final PoissonLoss loss = PoissonLoss.getInstance();
        LossTestUtil.checkPredictionGradient(loss, 2.0, 3.0, 1e-6, 1e-9);
        assertEquals(0.0, loss.evaluate(0.0, 0.0), 0.0);
        assertEquals(1.0, loss.differentiate(0.0, 0.0), 0.0);
        assertEquals(Double.POSITIVE_INFINITY, loss.evaluate(0.0, 2.0), 0.0);
    }
}
