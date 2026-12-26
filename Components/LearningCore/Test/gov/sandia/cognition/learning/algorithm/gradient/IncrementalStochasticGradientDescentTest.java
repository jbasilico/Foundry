/*
 * File:            IncrementalStochasticGradientDescentTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2026 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.gradient;

import gov.sandia.cognition.learning.algorithm.factor.machine.FactorizationMachine;
import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.cost.L2RegularizationCostFunction;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Tests {@link IncrementalStochasticGradientDescent}.
 *
 * @since 4.1.0
 */
public class IncrementalStochasticGradientDescentTest
{
    /** Each step uses the current parameters and leaves the seed intact. */
    @Test
    public void testUpdate()
    {
        final FactorizationMachine initial = new FactorizationMachine(1, 0);
        initial.setBias(4.0);
        final IncrementalStochasticGradientDescent<Vector, Double,
            FactorizationMachine> learner =
                new IncrementalStochasticGradientDescent<>();
        learner.setInitial(initial);
        learner.setCostFunction(new L2RegularizationCostFunction(2.0));
        learner.setLearningRate(0.25);
        final FactorizationMachine model = learner.createInitialLearnedObject();
        final InputOutputPair<Vector, Double> pair =
            DefaultInputOutputPair.create(
                VectorFactory.getDefault().createVector(1), 0.0);
        learner.update(model, pair);
        assertEquals(2.0, model.getBias(), 0.0);
        learner.update(model, pair);
        assertEquals(1.0, model.getBias(), 0.0);
        assertEquals(4.0, learner.createInitialLearnedObject().getBias(), 0.0);
    }
}
