/*
 * File:            SumDifferentiableCostFunctionTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.cost;

import gov.sandia.cognition.learning.algorithm.factor.machine.FactorizationMachine;
import gov.sandia.cognition.math.matrix.Vector;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import org.junit.Test;
import static org.junit.Assert.*;

/** Tests the value, gradient and ownership of a sum of costs. */
public class SumDifferentiableCostFunctionTest
{
    /** The two penalties apply to both the bias and the weight. */
    @Test
    public void testSum()
    {
        final FactorizationMachine model = new FactorizationMachine(1, 0);
        model.setBias(3.0);
        model.getWeights().set(0, -4.0);
        final SumDifferentiableCostFunction<FactorizationMachine, Object,
            L2RegularizationCostFunction> sum =
                new SumDifferentiableCostFunction<>(
                    new L2RegularizationCostFunction(2.0),
                    new L2RegularizationCostFunction(3.0));
        assertEquals(62.5, sum.computeCost(model), 0.0);
        assertEquals(62.5, sum.evaluateAsDouble(model), 0.0);
        final Vector expected = model.convertToVector().scale(5.0);
        assertTrue(expected.equals(sum.computeParameterGradient(model), 0.0));
        assertEquals(3.0, model.getBias(), 0.0);
    }

    /** Replacing the list must propagate the current data to the new terms. */
    @Test
    public void testSetCostFunctions()
    {
        final SumDifferentiableCostFunction<FactorizationMachine, Object,
            L2RegularizationCostFunction> sum =
                new SumDifferentiableCostFunction<>();
        assertTrue(sum.getCostFunctions().isEmpty());
        assertEquals(0.0, sum.computeCost(null), 0.0);
        final Object data = new Object();
        sum.setCostParameters(data);
        final L2RegularizationCostFunction term =
            new L2RegularizationCostFunction();
        sum.setCostFunctions(Collections.singletonList(term));
        assertSame(data, term.getCostParameters());
        sum.setCostParameters(null);
        assertNull(term.getCostParameters());
    }

    /** Cloning must not redirect the original terms to the clone's data. */
    @Test
    public void testClone()
    {
        final L2RegularizationCostFunction term =
            new L2RegularizationCostFunction();
        final List<L2RegularizationCostFunction> terms = new ArrayList<>();
        terms.add(term);
        final SumDifferentiableCostFunction<FactorizationMachine, Object,
            L2RegularizationCostFunction> sum =
                new SumDifferentiableCostFunction<>(terms);
        terms.clear();
        assertSame(term, sum.getCostFunctions().get(0));
        final List<Integer> data = new ArrayList<>();
        sum.setCostParameters(data);
        final AbstractCostFunction<FactorizationMachine, Object> copy =
            sum.clone();
        assertSame(data, term.getCostParameters());
        copy.setCostParameters(new Object());
        assertSame(data, term.getCostParameters());
        term.setRegularizationWeight(0.0);
        final FactorizationMachine model = new FactorizationMachine(1, 0);
        model.setBias(2.0);
        assertEquals(2.0, copy.evaluateAsDouble(model), 0.0);
    }
}
