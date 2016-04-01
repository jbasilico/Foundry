/*
 * File:            SquaredErrorLossTest.java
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
 * Unit tests for class {@link SquaredErrorLoss}.
 * 
 * @author Justin Basilico
 * @since  3.4.4
 */
public class SquaredErrorLossTest
    extends Object
{
    
    /** Random number generator for test. */
    protected Random random = new Random(12333);
    
    public SquaredErrorLossTest()
    {
        super();
    }
    
    /**
     * Test of constructors of class SquaredErrorLoss.
     */
    @Test
    public void testConstructors()
    {
        SquaredErrorLoss instance = new SquaredErrorLoss();
        assertNotNull(instance);
    }

    /**
     * Test of evaluate method, of class SquaredErrorLoss.
     */
    @Test
    public void testEvaluate()
    {
        SquaredErrorLoss instance = new SquaredErrorLoss();
        assertEquals(0.0, instance.evaluate(0.0, 0.0), 0.0);
        assertEquals(0.5, instance.evaluate(0.0, 1.0), 0.0);
        assertEquals(0.5, instance.evaluate(0.0, -1.0), 0.0);
        assertEquals(0.5, instance.evaluate(1.0, 0.0), 0.0);
        assertEquals(0.0, instance.evaluate(1.0, 1.0), 0.0);
        assertEquals(2.0, instance.evaluate(1.0, -1.0), 0.0);
        assertEquals(0.5, instance.evaluate(-1.0, 0.0), 0.0);
        assertEquals(0.0, instance.evaluate(-1.0, -1.0), 0.0);        
        assertEquals(2.0, instance.evaluate(-1.0, 1.0), 0.0);
        
        assertEquals(0.125, instance.evaluate(1.0, 1.5), 0.0);
        assertEquals(0.125, instance.evaluate(2.0, 1.5), 0.0);
    }

    /**
     * Test of differentiate method, of class SquaredErrorLoss.
     */
    @Test
    public void testDifferentiate()
    {
        SquaredErrorLoss instance = new SquaredErrorLoss();
        assertEquals(0.0, instance.evaluate(0.0, 0.0), 0.0);
        assertEquals(-1.0, instance.differentiate(0.0, 1.0), 0.0);
        assertEquals(1.0, instance.differentiate(0.0, -1.0), 0.0);
        assertEquals(1.0, instance.differentiate(1.0, 0.0), 0.0);
        assertEquals(-1.0, instance.differentiate(-1.0, 0.0), 0.0);
        assertEquals(0.0, instance.differentiate(1.0, 1.0), 0.0);
        assertEquals(0.0, instance.differentiate(-1.0, -1.0), 0.0);
        
        assertEquals(-2.0, instance.differentiate(-1.0, 1.0), 0.0);
        assertEquals(-0.5, instance.differentiate(1.0, 1.5), 0.0);
        assertEquals(0.5, instance.differentiate(2.0, 1.5), 0.0);
        
        for (int i = 0; i < 100; i++)
        {
            LossTestUtil.checkPredictionGradient(instance, 
                this.random.nextGaussian(), this.random.nextGaussian(), 
                1e-4, 1e-10);
        }
    }

    /**
     * Test of getInstance method, of class SquaredErrorLoss.
     */
    @Test
    public void testGetInstance()
    {
        SquaredErrorLoss instance = SquaredErrorLoss.getInstance();
        assertNotNull(instance);
        assertSame(instance, SquaredErrorLoss.getInstance());
    }
    
    
}
