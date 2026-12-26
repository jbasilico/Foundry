/*
 * File:            AdaptiveGradientTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2026 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.gradient;

import gov.sandia.cognition.algorithm.initializer.PrototypeInitializer;
import gov.sandia.cognition.learning.algorithm.factor.machine.FactorizationMachine;
import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.cost.L2RegularizationCostFunction;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Tests {@link AdaptiveGradient}.
 *
 * @since 4.1.0
 */
public class AdaptiveGradientTest
{
    /** Seed used for the order of examples. */
    protected Random random = new Random(1);

    /** Check two steps, a fresh run and release of the accumulated squares. */
    @Test
    public void testLearn()
    {
        final FactorizationMachine initial = new FactorizationMachine(1, 0);
        initial.setBias(2.0);
        final AdaptiveGradient<Vector, Double,
            List<InputOutputPair<Vector, Double>>, FactorizationMachine>
            learner = new AdaptiveGradient<>(new L2RegularizationCostFunction(),
                new PrototypeInitializer<>(initial), 2, 1.0, 0.0, 0.0,
                this.random);
        assertSame(this.random, learner.getRandom());
        final List<InputOutputPair<Vector, Double>> data =
            Collections.singletonList(DefaultInputOutputPair.create(
                VectorFactory.getDefault().createVector(1), 0.0));
        // Gradients 2 and 1 give squared sums 4 and 5.
        final double expected = 1.0 - 1.0 / Math.sqrt(5.0);
        assertEquals(expected, learner.learn(data).getBias(), 1e-12);
        assertEquals(expected, learner.learn(data).getBias(), 1e-12);
        assertEquals(2.0, initial.getBias(), 0.0);
        assertNull(learner.sumSquaredGradients);
    }
}
