/*
 * File:            L2RegularizationCostFunctionTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.cost;

import gov.sandia.cognition.learning.function.scalar.SigmoidFunction;
import gov.sandia.cognition.learning.function.vector.GeneralizedLinearModel;
import gov.sandia.cognition.math.matrix.mtj.Vector3;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Unit tests for class {@link L2RegularizationCostFunction}.
 * 
 * @author  Justin Basilico
 * @since   3.4.2
 */
public class L2RegularizationCostFunctionTest
    extends Object
{
    
    /**
     * Creates a new test.
     */
    public L2RegularizationCostFunctionTest()
    {
        super();
    }

    /**
     * Test of constructors method of class L2RegularizationCostFunction.
     */
    @Test
    public void testConstructors()
    {
        double regularizationWeight = L2RegularizationCostFunction.DEFAULT_REGULARIZATION_WEIGHT;
        L2RegularizationCostFunction instance = new L2RegularizationCostFunction();
        assertEquals(regularizationWeight, instance.getRegularizationWeight(), 0.0);
        
        regularizationWeight = 3.3 * regularizationWeight;
        instance = new L2RegularizationCostFunction(regularizationWeight);
        assertEquals(regularizationWeight, instance.getRegularizationWeight(), 0.0);
    }
    
    /**
     * Test of clone method, of class L2RegularizationCostFunction.
     */
    @Test
    public void testClone()
    {
        double regularizationWeight = 3.333;
        L2RegularizationCostFunction instance = new L2RegularizationCostFunction(regularizationWeight);
        L2RegularizationCostFunction result = instance.clone();
        assertNotSame(result, instance);
        assertEquals(regularizationWeight, result.getRegularizationWeight(), 0.0);
        assertNotSame(result, instance.clone());
    }

    /**
     * Test of evaluateAsDouble method, of class L2RegularizationCostFunction.
     */
    @Test
    public void testEvaluateAsDouble()
    {
        L2RegularizationCostFunction instance = new L2RegularizationCostFunction(3.0);
        
        GeneralizedLinearModel function = new GeneralizedLinearModel(3, 1, new SigmoidFunction());
        function.getDiscriminant().getDiscriminant().zero();
        assertEquals(0.0, instance.evaluateAsDouble(function), 0.0);
        
        function.getDiscriminant().getDiscriminant().set(0, 0, 2);
        function.getDiscriminant().getDiscriminant().set(0, 1, 2);
        assertEquals(4.0 * 3.0, instance.evaluateAsDouble(function), 1e-10);
    }

    /**
     * Test of computeCost method, of class L2RegularizationCostFunction.
     */
    @Test
    public void testComputeCost()
    {
        L2RegularizationCostFunction instance = new L2RegularizationCostFunction(3.0);
        
        GeneralizedLinearModel function = new GeneralizedLinearModel(3, 1, new SigmoidFunction());
        function.getDiscriminant().getDiscriminant().zero();
        assertEquals(0.0, instance.computeCost(function), 0.0);
        
        function.getDiscriminant().getDiscriminant().set(0, 0, 2);
        function.getDiscriminant().getDiscriminant().set(0, 1, 2);
        assertEquals(4.0 * 3.0, instance.computeCost(function), 1e-10);
    }

    /**
     * Test of computeParameterGradient method, of class L2RegularizationCostFunction.
     */
    @Test
    public void testComputeParameterGradient()
    {
        L2RegularizationCostFunction instance = new L2RegularizationCostFunction(3.0);
        
        GeneralizedLinearModel function = new GeneralizedLinearModel(3, 1, new SigmoidFunction());
        function.getDiscriminant().getDiscriminant().zero();
        assertEquals(new Vector3(), instance.computeParameterGradient(function));
        
        
        function.getDiscriminant().getDiscriminant().set(0, 0, 2);
        function.getDiscriminant().getDiscriminant().set(0, 1, 2);
        assertEquals(new Vector3(6.0, 6.0, 0.0), instance.computeParameterGradient(function));
    }

    /**
     * Test of getRegularizationWeight method, of class L2RegularizationCostFunction.
     */
    @Test
    public void testGetRegularizationWeight()
    {
        this.testSetRegularizationWeight();
    }

    /**
     * Test of setRegularizationWeight method, of class L2RegularizationCostFunction.
     */
    @Test
    public void testSetRegularizationWeight()
    {
        double regularizationWeight = L2RegularizationCostFunction.DEFAULT_REGULARIZATION_WEIGHT;
        L2RegularizationCostFunction instance = new L2RegularizationCostFunction();
        assertEquals(regularizationWeight, instance.getRegularizationWeight(), 0.0);
        
        regularizationWeight = 3.4;
        instance.setRegularizationWeight(regularizationWeight);
        assertEquals(regularizationWeight, instance.getRegularizationWeight(), 0.0);
        
        regularizationWeight = 0.0;
        instance.setRegularizationWeight(regularizationWeight);
        assertEquals(regularizationWeight, instance.getRegularizationWeight(), 0.0);
        
        boolean exceptionThrown = false;
        try
        {
            instance.setRegularizationWeight(-1.0);
        }
        catch (IllegalArgumentException e)
        {
            exceptionThrown = true;
        }
        finally
        {
            assertTrue(exceptionThrown);
        }

    }
    
}
