/*
 * File:            SigmoidLossTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Unit tests for class {@link SigmodLoss}.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class SigmoidLossTest
{
    
    /** Random number generator for test. */
    protected Random random = new Random(12333);
    
    /**
     * Creates a new test.
     */
    public SigmoidLossTest()
    {
        super();
    }

    /**
     * Test of constructors of class SigmoidLoss.
     */
    @Test
    public void testConstructors()
    {
        SigmoidLoss instance = new SigmoidLoss();
        assertNotNull(instance);
    }
    
    /**
     * Test of evaluate method, of class SigmoidLoss.
     */
    @Test
    public void testEvaluate_double_double()
    {
        SigmoidLoss instance = new SigmoidLoss();
        assertEquals(0.5, instance.evaluate(0.0, +1.0), 0.0);
        assertEquals(0.5, instance.evaluate(0.0, -1.0), 0.0);
        assertEquals(0.0, instance.evaluate(100.0, +1.0), 1e-5);
        assertEquals(1.0, instance.evaluate(100.0, -1.0), 1e-5);
        assertEquals(1.0, instance.evaluate(-100.0, +1.0), 1e-5);
        assertEquals(0.0, instance.evaluate(-100.0, -1.0), 1e-5);
        fail("The test case is a prototype.");
    }

    /**
     * Test of differentiate method, of class SigmoidLoss.
     */
    @Test
    public void testDifferentiate_double_double()
    {
        SigmoidLoss instance = new SigmoidLoss();
        assertEquals(0.5, instance.differentiate(0.0, +1.0), 0.0);
        assertEquals(0.5, instance.differentiate(0.0, -1.0), 0.0);
        assertEquals(0.0, instance.differentiate(100.0, +1.0), 1e-5);
        assertEquals(1.0, instance.differentiate(100.0, -1.0), 1e-5);
        assertEquals(1.0, instance.differentiate(-100.0, +1.0), 1e-5);
        assertEquals(0.0, instance.differentiate(-100.0, -1.0), 1e-5);
        
        for (int i = 0; i < 100; i++)
        {
            LossTestUtil.checkPredictionGradient(instance, 
                this.random.nextGaussian(), this.random.nextGaussian(), 
                1e-4, 1e-10);
        }

        fail("The test case is a prototype.");
    }

    /**
     * Test of evaluate method, of class SigmoidLoss.
     */
    @Test
    public void testEvaluate_double_boolean()
    {
        SigmoidLoss instance = new SigmoidLoss();
        assertEquals(0.5, instance.evaluate(0.0, true), 0.0);
        assertEquals(0.5, instance.evaluate(0.0, false), 0.0);
        assertEquals(0.0, instance.evaluate(100.0, true), 1e-5);
        assertEquals(1.0, instance.evaluate(100.0, false), 1e-5);
        assertEquals(1.0, instance.evaluate(-100.0, true), 1e-5);
        assertEquals(0.0, instance.evaluate(-100.0, false), 1e-5);
        fail("The test case is a prototype.");
    }

    /**
     * Test of differentiate method, of class SigmoidLoss.
     */
    @Test
    public void testDifferentiate_double_boolean()
    {
        SigmoidLoss instance = new SigmoidLoss();
        for (int i = 0; i < 100; i++)
        {
            LossTestUtil.checkPredictionGradient(instance, 
                this.random.nextGaussian(), this.random.nextBoolean(), 
                1e-4, 1e-10);
        }
        fail("The test case is a prototype.");
    }
    
}
